# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Top-K Score Centering (arXiv:2609.20807) for off-policy RL with optional Token-TIS/IcePop."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional

import torch

from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.rollout_corr_helper import _parse_rollout_is_threshold
from verl.utils.torch_functional import masked_mean


@dataclass
class ScoreCenteringFusedContext:
    """Thread/task-local carrier passing top-K token IDs and response-only masks into fused ``lm_head`` kernels.

    Attributes:
        topk_ids (Optional[torch.Tensor]): Packed top-K token IDs aligned with ``shift_labels``
            (shape ``(1, total_nnz, K)`` or ``(total_nnz, K)``), using ``-1`` for prompt/pad
            positions that do not participate in Score Centering. ``None`` when only response-only
            ``lm_head`` skipping is active (e.g. ``compute_old_log_prob``). Defaults to ``None``.
        active_mask (Optional[torch.Tensor]): Optional boolean mask aligned with packed tokens
            (shape ``(1, total_nnz)`` or ``(total_nnz,)``). When set, fused ``lm_head`` kernels
            compute matmul/logsumexp/backward exclusively on ``True`` (response) positions and leave
            ``False`` (prompt/padding) positions as zeros. Defaults to ``None`` (compute all tokens).
        compute_entropy (bool): Whether to compute token entropy inside fused ``lm_head`` forward.
            When ``False``, skips ``probs`` and ``probs * logits`` materialization. Defaults to ``True``.
        head_log_probs (Optional[torch.Tensor]): Populated by ``FusedLinearForPPO`` during
            forward with float32 trainer log-probabilities at ``topk_ids`` (same shape as
            ``topk_ids``). Defaults to ``None``.
    """

    topk_ids: Optional[torch.Tensor] = None
    active_mask: Optional[torch.Tensor] = None
    compute_entropy: bool = True
    head_log_probs: Optional[torch.Tensor] = None


_ACTIVE_SC_CONTEXT: ContextVar[Optional[ScoreCenteringFusedContext]] = ContextVar(
    "verl_score_centering_fused_context",
    default=None,
)


def get_active_score_centering_context() -> Optional[ScoreCenteringFusedContext]:
    """Return the active Score Centering fused-kernel context, or ``None`` if inactive.

    Returns:
        Optional[ScoreCenteringFusedContext]: Active context inside ``score_centering_fused_context``,
            or ``None`` when neither Score Centering nor response-only ``lm_head`` masking is active.
    """
    return _ACTIVE_SC_CONTEXT.get()


@contextmanager
def score_centering_fused_context(
    topk_ids: Optional[torch.Tensor],
    *,
    active_mask: Optional[torch.Tensor] = None,
    compute_entropy: bool = True,
) -> Iterator[Optional[ScoreCenteringFusedContext]]:
    """Activate Score Centering top-K gathering and/or response-only masking inside ``FusedLinearForPPO``.

    Args:
        topk_ids (Optional[torch.Tensor]): Packed top-K token IDs aligned with ``shift_labels``,
            with ``-1`` on prompt/padding tokens. When ``None`` and ``active_mask`` is also ``None``,
            yields ``None`` without altering the active context.
        active_mask (Optional[torch.Tensor]): Optional boolean mask of response positions aligned
            with ``shift_labels``; when set, fused ``lm_head`` skips prompt/padding positions.
            Defaults to ``None``.
        compute_entropy (bool): Whether fused ``lm_head`` forward needs token entropy.
            Defaults to ``True``.

    Yields:
        Optional[ScoreCenteringFusedContext]: Active context whose ``head_log_probs`` attribute
            is populated during the model forward pass when ``topk_ids`` is provided, or ``None``
            when both ``topk_ids`` and ``active_mask`` are ``None``.
    """
    if topk_ids is None and active_mask is None:
        yield None
        return
    ctx = ScoreCenteringFusedContext(
        topk_ids=topk_ids,
        active_mask=active_mask,
        compute_entropy=bool(compute_entropy),
    )
    token = _ACTIVE_SC_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_SC_CONTEXT.reset(token)


def parse_sc_is_bounds(
    rollout_is: Optional[str],
    rollout_is_threshold: str | float | None,
) -> tuple[Optional[float], Optional[float]]:
    """Resolve optional Token-level IS bounds composed with Score Centering.

    Args:
        rollout_is (Optional[str]): Rollout IS level (``None`` for pure Score Centering,
            ``"token"`` for Token-TIS or Token-IcePop).
        rollout_is_threshold (str | float | None): Upper TIS cap (float or float-like string)
            or ``"lower_upper"`` IcePop bounds; ignored when ``rollout_is`` is ``None``.

    Returns:
        tuple[Optional[float], Optional[float]]: ``(upper, lower)`` bounds. ``(None, None)``
            means pure Score Centering; ``(upper, None)`` means Token-TIS; ``(upper, lower)``
            means Token-IcePop.

    Raises:
        ValueError: If ``rollout_is`` is unsupported (e.g. ``"sequence"``) or threshold is invalid.
    """
    if rollout_is is None or str(rollout_is).strip().lower() in ("", "none", "null"):
        return None, None
    mode = str(rollout_is).strip().lower()
    if mode != "token":
        raise ValueError(
            f"Score Centering only composes with rollout_is=None or rollout_is='token', got {rollout_is!r}."
        )
    if rollout_is_threshold is None:
        raise ValueError("rollout_is_threshold must be set when composing Score Centering with rollout_is='token'.")
    return _parse_rollout_is_threshold(rollout_is_threshold)


def build_packed_response_mask(
    prompts: torch.Tensor,
    responses: torch.Tensor,
    total_nnz: int,
) -> torch.Tensor:
    """Build a 1D boolean mask marking response-predicting positions in a packed full sequence.

    Marks ``seq_offset - resp_len - 1 .. seq_offset - 2`` as ``True`` (exact positions extracted by
    ``no_padding_2_padding`` / ``build_packed_topk_ids``) and prompt/boundary positions as ``False``.

    Args:
        prompts (torch.Tensor): Nested jagged or padded prompt token IDs.
        responses (torch.Tensor): Nested jagged or padded response token IDs.
        total_nnz (int): Total packed token count across ``prompts + responses`` in this micro-batch.

    Returns:
        torch.Tensor: Boolean tensor of shape ``(total_nnz,)`` on ``responses``'s device.

    Raises:
        ValueError: If any prompt length is zero or cumulative offsets do not match ``total_nnz``.
    """
    prompt_lens = prompts.offsets().diff() if prompts.is_nested else torch.full(
        (prompts.shape[0],), prompts.shape[1], dtype=torch.int64, device=prompts.device
    )
    response_lens = responses.offsets().diff() if responses.is_nested else torch.full(
        (responses.shape[0],), responses.shape[1], dtype=torch.int64, device=responses.device
    )
    if prompt_lens.eq(0).any():
        raise ValueError(f"build_packed_response_mask requires prompt_len > 0, got {prompt_lens.tolist()}")

    seq_lens = prompt_lens + response_lens
    seq_offsets = seq_lens.cumsum(dim=0)
    if int(seq_offsets[-1].item()) != int(total_nnz):
        raise ValueError(f"Packed token count mismatch: offsets end at {seq_offsets[-1].item()}, total_nnz={total_nnz}")

    mask = torch.zeros((total_nnz,), dtype=torch.bool, device=responses.device)
    for idx in range(len(response_lens)):
        rlen = int(response_lens[idx].item())
        if rlen == 0:
            continue
        dst_end = int(seq_offsets[idx].item()) - 1
        dst_start = dst_end - rlen
        mask[dst_start:dst_end] = True
    return mask


def build_packed_topk_ids(
    rollout_topk_ids: torch.Tensor,
    prompts: torch.Tensor,
    responses: torch.Tensor,
    total_nnz: int,
) -> torch.Tensor:
    """Align response-only ``rollout_topk_ids`` onto packed full-sequence positions.

    Positions ``seq_offset - resp_len - 1 .. seq_offset - 2`` predict the response tokens
    ``0 .. resp_len - 1`` (matching ``input_ids_rmpad_rolled`` and ``no_padding_2_padding``).
    Prompt and final-boundary positions are filled with ``-1``.

    Args:
        rollout_topk_ids (torch.Tensor): Nested jagged tensor of shape ``(bsz, j_resp, K)``
            or padded tensor of shape ``(bsz, max_resp, K)`` containing sampler top-K token IDs.
        prompts (torch.Tensor): Nested jagged tensor of prompt token IDs (shape ``(bsz, j_prompt)``).
        responses (torch.Tensor): Nested jagged tensor of response token IDs (shape ``(bsz, j_resp)``).
        total_nnz (int): Total packed token count across ``prompts + responses`` in this micro-batch.

    Returns:
        torch.Tensor: Packed int64 tensor of shape ``(total_nnz, K)`` on ``rollout_topk_ids``'s device.

    Raises:
        ValueError: If sequence offsets do not match ``total_nnz`` or shapes disagree.
    """
    prompt_lens = prompts.offsets().diff() if prompts.is_nested else torch.full(
        (prompts.shape[0],), prompts.shape[1], dtype=torch.int64, device=prompts.device
    )
    response_lens = responses.offsets().diff() if responses.is_nested else torch.full(
        (responses.shape[0],), responses.shape[1], dtype=torch.int64, device=responses.device
    )
    if prompt_lens.eq(0).any():
        raise ValueError(f"build_packed_topk_ids requires prompt_len > 0, got {prompt_lens.tolist()}")

    seq_lens = prompt_lens + response_lens
    seq_offsets = seq_lens.cumsum(dim=0)
    if int(seq_offsets[-1].item()) != int(total_nnz):
        raise ValueError(f"Packed token count mismatch: offsets end at {seq_offsets[-1].item()}, total_nnz={total_nnz}")

    if rollout_topk_ids.is_nested:
        raw_vals = rollout_topk_ids.values()
        if raw_vals.ndim != 2:
            raise ValueError(f"Expected nested rollout_topk_ids values to be 2D (total_resp, K), got {raw_vals.shape}")
        k_width = int(raw_vals.shape[1])
        device = raw_vals.device
        resp_offsets = rollout_topk_ids.offsets()
        packed = torch.full((total_nnz, k_width), -1, dtype=torch.int64, device=device)
        for idx in range(len(response_lens)):
            rlen = int(response_lens[idx].item())
            if rlen == 0:
                continue
            src_start = int(resp_offsets[idx].item())
            src_end = int(resp_offsets[idx + 1].item())
            if src_end - src_start != rlen:
                raise ValueError(
                    f"Sample {idx} rollout_topk_ids length ({src_end - src_start}) != response length ({rlen})"
                )
            dst_end = int(seq_offsets[idx].item()) - 1
            dst_start = dst_end - rlen
            packed[dst_start:dst_end] = raw_vals[src_start:src_end].to(dtype=torch.int64)
        return packed

    if rollout_topk_ids.ndim != 3:
        raise ValueError(f"Expected padded rollout_topk_ids to be 3D (bsz, max_resp, K), got {rollout_topk_ids.shape}")
    k_width = int(rollout_topk_ids.shape[2])
    packed = torch.full((total_nnz, k_width), -1, dtype=torch.int64, device=rollout_topk_ids.device)
    for idx in range(len(response_lens)):
        rlen = int(response_lens[idx].item())
        if rlen == 0:
            continue
        dst_end = int(seq_offsets[idx].item()) - 1
        dst_start = dst_end - rlen
        packed[dst_start:dst_end] = rollout_topk_ids[idx, :rlen].to(dtype=torch.int64)
    return packed


def compute_score_centering_coefficients(
    train_head_logp: torch.Tensor,
    samp_head_logp: torch.Tensor,
    *,
    rollout_is: Optional[str] = None,
    rollout_is_threshold: str | float | None = 2.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute detached Top-K Score Centering coefficients ``c_t(v)`` (arXiv:2609.20807).

    With sampler head distribution ``q_t(v)`` on ``S_t`` (remaining tail ``q_tail``) and trainer
    head distribution ``p_theta(v)`` (remaining tail ``p_tail``), modeling the tail as
    ``q_tilde(v) = beta_t * p_theta(v)`` with ``beta_t = q_tail / p_tail`` collapses the full
    vocabulary expected score drift to the ``K`` head tokens:

    - Pure Score Centering (``rollout_is=None``):
      ``c_t(v) = q_t(v) - beta_t * p_theta(v)``.
    - Composed with Token-TIS (``rollout_is='token'``, upper cap ``C``):
      ``c_t(v) = min(p_theta(v), C * q_t(v)) - min(1, C * beta_t) * p_theta(v)``.
    - Composed with Token-IcePop (``rollout_is='token'``, bounds ``[L, U]``):
      ``c_t(v) = p_theta(v) * 1[L <= p/q <= U] - 1[L <= 1/beta <= U] * p_theta(v)``.

    Args:
        train_head_logp (torch.Tensor): Trainer log-probabilities at sampler top-K IDs,
            shape ``(..., K)``.
        samp_head_logp (torch.Tensor): Sampler log-probabilities at top-K IDs, shape ``(..., K)``.
            Non-finite entries (e.g. ``-inf``) mark padded slots and are masked out.
        rollout_is (Optional[str]): Optional IS composition mode (``None`` or ``"token"``).
            Defaults to ``None``.
        rollout_is_threshold (str | float | None): TIS upper threshold or ``"lower_upper"`` IcePop
            bounds. Defaults to ``2.0``.
        eps (float): Minimum tail mass denominator floor for numerical stability. Defaults to ``1e-6``.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]: Detached float32 coefficient tensor ``c_head``
            of shape ``(..., K)`` and a diagnostic dict containing per-position float32 tensors
            ``q_tail``, ``p_tail``, ``beta``, ``gamma``, and ``c_abs_sum`` (shape ``(...)``).

    Raises:
        ValueError: If ``train_head_logp`` and ``samp_head_logp`` shapes differ or ``rollout_is``
            is invalid.
    """
    if train_head_logp.shape != samp_head_logp.shape:
        raise ValueError(
            f"train_head_logp shape {tuple(train_head_logp.shape)} != "
            f"samp_head_logp shape {tuple(samp_head_logp.shape)}"
        )
    upper, lower = parse_sc_is_bounds(rollout_is, rollout_is_threshold)

    with torch.no_grad():
        samp_fp32 = samp_head_logp.float()
        train_fp32 = train_head_logp.float()
        valid_mask = torch.isfinite(samp_fp32) & torch.isfinite(train_fp32)
        has_valid = valid_mask.any(dim=-1)

        zeros = torch.zeros_like(samp_fp32)
        q_head = torch.where(valid_mask, torch.exp(samp_fp32.clamp(max=0.0)), zeros)
        p_head = torch.where(valid_mask, torch.exp(train_fp32.clamp(max=0.0)), zeros)

        q_tail = (1.0 - q_head.sum(dim=-1)).clamp(min=0.0)
        p_tail_raw = (1.0 - p_head.sum(dim=-1)).clamp(min=0.0)
        both_full = (q_tail <= eps) & (p_tail_raw <= eps)
        p_tail_safe = p_tail_raw.clamp(min=eps)
        beta = torch.where(both_full, torch.ones_like(q_tail), q_tail / p_tail_safe)

        if upper is None:
            u_head = q_head
            gamma = beta
        elif lower is None:
            u_head = torch.minimum(p_head, upper * q_head)
            gamma = torch.minimum(torch.ones_like(beta), upper * beta)
        else:
            in_head = valid_mask & (p_head >= lower * q_head) & (p_head <= upper * q_head)
            u_head = torch.where(in_head, p_head, zeros)
            in_tail = (1.0 >= lower * beta) & (1.0 <= upper * beta)
            gamma = torch.where(in_tail, torch.ones_like(beta), torch.zeros_like(beta))

        c_head = torch.where(valid_mask, u_head - gamma.unsqueeze(-1) * p_head, zeros)
        c_head = torch.where(has_valid.unsqueeze(-1), c_head, zeros)

        diagnostics: dict[str, torch.Tensor] = {
            "q_tail": torch.where(has_valid, q_tail, torch.zeros_like(q_tail)),
            "p_tail": torch.where(has_valid, p_tail_raw, torch.zeros_like(p_tail_raw)),
            "beta": torch.where(has_valid, beta, torch.ones_like(beta)),
            "gamma": torch.where(has_valid, gamma, torch.ones_like(gamma)),
            "c_abs_sum": c_head.abs().sum(dim=-1),
        }
    return c_head.detach(), diagnostics


def compute_score_centering_loss(
    train_head_logp: torch.Tensor,
    samp_head_logp: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    loss_agg_mode: str,
    global_batch_info: dict[str, Any],
    rollout_is: Optional[str] = None,
    rollout_is_threshold: str | float | None = 2.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the additive Top-K Score Centering loss term and diagnostics.

    The returned scalar loss is added directly to the DAPO / PPO policy loss so that
    ``grad(L_pg + L_sc) = -A_t * (w_t * grad log p(y_t) - sum_{v in S_t} sg(c_t(v)) * grad log p(v))``.

    Args:
        train_head_logp (torch.Tensor): Trainer top-K log-probabilities of shape ``(bsz, resp_len, K)``.
        samp_head_logp (torch.Tensor): Sampler top-K log-probabilities of shape ``(bsz, resp_len, K)``.
        advantages (torch.Tensor): Per-token advantages of shape ``(bsz, resp_len)``.
        response_mask (torch.Tensor): Boolean/binary mask of valid response tokens, shape ``(bsz, resp_len)``.
        loss_agg_mode (str): ``verl`` loss aggregation mode (e.g. ``"token-mean"``).
        global_batch_info (dict[str, Any]): Global DP/token normalization dictionary matching ``ppo_loss``.
        rollout_is (Optional[str]): Optional IS mode (``None`` or ``"token"``). Defaults to ``None``.
        rollout_is_threshold (str | float | None): TIS upper threshold or IcePop bounds. Defaults to ``2.0``.
        eps (float): Tail denominator floor. Defaults to ``1e-6``.

    Returns:
        tuple[torch.Tensor, dict[str, float]]: Scalar differentiable ``sc_loss`` tensor and
            detached Python-float diagnostic metrics dict.
    """
    c_head, diag = compute_score_centering_coefficients(
        train_head_logp=train_head_logp,
        samp_head_logp=samp_head_logp,
        rollout_is=rollout_is,
        rollout_is_threshold=rollout_is_threshold,
        eps=eps,
    )
    valid_mask = torch.isfinite(samp_head_logp)
    safe_train_lp = torch.where(valid_mask, train_head_logp.float(), torch.zeros_like(train_head_logp, dtype=torch.float32))
    logp_correction = (c_head * safe_train_lp).sum(dim=-1)
    sc_loss_mat = advantages.float() * logp_correction
    sc_loss = agg_loss(
        loss_mat=sc_loss_mat,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        **global_batch_info,
    )

    mask_f = response_mask.float()
    metrics: dict[str, float] = {
        "actor/sc_q_tail_mean": masked_mean(diag["q_tail"], mask_f).detach().item(),
        "actor/sc_p_tail_mean": masked_mean(diag["p_tail"], mask_f).detach().item(),
        "actor/sc_beta_mean": masked_mean(diag["beta"], mask_f).detach().item(),
        "actor/sc_gamma_mean": masked_mean(diag["gamma"], mask_f).detach().item(),
        "actor/sc_c_abs_sum_mean": masked_mean(diag["c_abs_sum"], mask_f).detach().item(),
    }
    return sc_loss, metrics
