# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from typing import Optional

import torch

try:
    from liger_kernel.ops import (
        LigerFusedLinearScaledCrossEntropyFunction as _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY,
    )
except ModuleNotFoundError as exc:
    if exc.name != "liger_kernel":
        raise
    _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY = None

try:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

    _FLASH_ATTN_CROSS_ENTROPY_AVAILABLE = True
except ImportError:
    _FLASH_ATTN_CROSS_ENTROPY_AVAILABLE = False


def _fused_linear_for_ppo_fwd(
    hidden_states: torch.FloatTensor,
    vocab_weights: torch.FloatTensor,
    input_ids: torch.LongTensor,
    temperature: float = 1.0,
    compute_entropy: bool = True,
) -> tuple[torch.FloatTensor, torch.FloatTensor]:
    logits = (hidden_states @ vocab_weights.t()) / temperature
    orig_dtype = logits.dtype
    logits = logits.to(torch.float32)

    if compute_entropy:
        lse = torch.logsumexp(logits, dim=-1)
        probs = torch.exp(logits - lse.unsqueeze(-1))
        entropy = lse - torch.sum(probs * logits, dim=-1)
        if _FLASH_ATTN_CROSS_ENTROPY_AVAILABLE and logits.is_cuda:
            per_token_entropy_loss = cross_entropy_loss(logits, input_ids)[0]
            token_log_probs = -per_token_entropy_loss
        else:
            token_logits = logits.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
            token_log_probs = token_logits - lse
        assert token_log_probs.dtype == torch.float32
        return token_log_probs, entropy.to(orig_dtype)

    if _FLASH_ATTN_CROSS_ENTROPY_AVAILABLE and logits.is_cuda:
        per_token_entropy_loss = cross_entropy_loss(logits, input_ids)[0]
        token_log_probs = -per_token_entropy_loss
    else:
        lse = torch.logsumexp(logits, dim=-1)
        token_logits = logits.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
        token_log_probs = token_logits - lse
    entropy = hidden_states.new_zeros(hidden_states.shape[0], dtype=orig_dtype)
    assert token_log_probs.dtype == torch.float32
    return token_log_probs, entropy


def _fused_linear_for_ppo_bwd(
    dlog_probs: Optional[torch.FloatTensor],
    dentropy: Optional[torch.FloatTensor],
    hidden_states: torch.FloatTensor,
    vocab_weights: torch.FloatTensor,
    input_ids: torch.LongTensor,
    temperature: float = 1.0,
) -> tuple[torch.FloatTensor, torch.FloatTensor]:
    logits = (hidden_states @ vocab_weights.t()) / temperature
    orig_dtype = logits.dtype
    logits = logits.to(torch.float32)

    probs = logits.softmax(dim=-1)

    dlogits = 0

    # Gradient from log_probs
    if dlog_probs is not None:
        one_hot_input = torch.zeros_like(logits).scatter_(-1, input_ids.unsqueeze(-1), 1)
        dlogits += dlog_probs.to(torch.float32).unsqueeze(-1) * (one_hot_input - probs)

    # Gradient from entropy
    if dentropy is not None:
        log_probs = logits.log_softmax(dim=-1)
        entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
        dlogits += probs * (log_probs + entropy.unsqueeze(-1)) * (-dentropy.unsqueeze(-1))

    dlogits = dlogits.to(orig_dtype) / temperature

    dhidden_states = dlogits @ vocab_weights
    dvocab_weights = dlogits.t() @ hidden_states

    return dhidden_states, dvocab_weights


class FusedLinearForPPOFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.FloatTensor,
        vocab_weights: torch.FloatTensor,
        input_ids: torch.LongTensor,
        temperature: float = 1.0,
        chunk_size: int = 512,
        active_mask: Optional[torch.Tensor] = None,
        compute_entropy: bool = True,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        ctx.set_materialize_grads(False)

        # Cast to a 2D tensor of the shape [T, D] for ease of working
        orig_ndim = hidden_states.ndim
        assert orig_ndim in (2, 3), f"Invalid hidden_states shape, received {hidden_states.shape}"

        orig_batch_size = -1
        hidden_requires_grad = hidden_states.requires_grad
        vocab_requires_grad = vocab_weights.requires_grad
        if orig_ndim == 3:
            assert input_ids.ndim == 2, f"input_ids shape doesn't match, {hidden_states.shape} {input_ids.shape}"
            orig_batch_size = hidden_states.shape[0]
            hidden_states = hidden_states.flatten(0, 1)
            input_ids = input_ids.flatten(0, 1)

        T = hidden_states.shape[0]

        # Allocate memory for outputs
        output_requires_grad = hidden_requires_grad or vocab_requires_grad
        # Logits are upcasted to fp32 before computing log_probs, which are also fp32
        log_probs = torch.zeros(T, device=hidden_states.device, dtype=torch.float32, requires_grad=output_requires_grad)
        entropy = hidden_states.new_zeros(T, requires_grad=output_requires_grad)

        active_idx: Optional[torch.Tensor] = None
        if active_mask is not None:
            flat_mask = active_mask.reshape(-1)
            assert flat_mask.shape[0] == T, f"active_mask len {flat_mask.shape[0]} != T {T}"
            active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            act_n = int(active_idx.numel())
            act_hidden = hidden_states.index_select(0, active_idx)
            act_ids = input_ids.index_select(0, active_idx)
            if act_n > 0:
                act_lp = torch.empty(act_n, device=hidden_states.device, dtype=torch.float32)
                act_ent = hidden_states.new_empty(act_n)
                for chunk_start in range(0, act_n, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, act_n)
                    c_lp, c_ent = _fused_linear_for_ppo_fwd(
                        hidden_states=act_hidden[chunk_start:chunk_end],
                        vocab_weights=vocab_weights,
                        input_ids=act_ids[chunk_start:chunk_end],
                        temperature=temperature,
                        compute_entropy=compute_entropy,
                    )
                    act_lp[chunk_start:chunk_end] = c_lp
                    act_ent[chunk_start:chunk_end] = c_ent
                log_probs.index_copy_(0, active_idx, act_lp)
                entropy.index_copy_(0, active_idx, act_ent)
            ctx.save_for_backward(act_hidden, vocab_weights, act_ids, active_idx)
        else:
            # Perform forward one chunk at a time across all tokens
            for chunk_start in range(0, T, chunk_size):
                chunk_end = min(chunk_start + chunk_size, T)

                chunk_log_probs, chunk_entropy = _fused_linear_for_ppo_fwd(
                    hidden_states=hidden_states[chunk_start:chunk_end],
                    vocab_weights=vocab_weights,
                    input_ids=input_ids[chunk_start:chunk_end],
                    temperature=temperature,
                    compute_entropy=compute_entropy,
                )
                log_probs[chunk_start:chunk_end] = chunk_log_probs
                entropy[chunk_start:chunk_end] = chunk_entropy
            ctx.save_for_backward(hidden_states, vocab_weights, input_ids)

        # Cast the output back to the original input dimension
        if orig_ndim == 3:
            log_probs = log_probs.view(orig_batch_size, -1)
            entropy = entropy.view(orig_batch_size, -1)

        ctx.orig_batch_size = orig_batch_size
        ctx.orig_ndim = orig_ndim
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        ctx.total_tokens = T
        ctx.hidden_requires_grad = hidden_requires_grad
        ctx.vocab_requires_grad = vocab_requires_grad
        ctx.has_active_idx = active_idx is not None

        return log_probs, entropy

    @staticmethod
    def backward(ctx, dlog_probs: Optional[torch.FloatTensor], dentropy: Optional[torch.FloatTensor]):
        assert dlog_probs is not None or dentropy is not None

        orig_batch_size = ctx.orig_batch_size
        orig_ndim = ctx.orig_ndim
        temperature = ctx.temperature
        chunk_size = ctx.chunk_size
        hidden_requires_grad = ctx.hidden_requires_grad
        vocab_requires_grad = ctx.vocab_requires_grad

        # Here orig_ndim refers to the orig_ndim of hidden_states
        if orig_ndim == 3:
            if dlog_probs is not None:
                dlog_probs = dlog_probs.flatten()
            if dentropy is not None:
                dentropy = dentropy.flatten()

        if ctx.has_active_idx:
            act_hidden, vocab_weights, act_ids, active_idx = ctx.saved_tensors
            act_n = act_hidden.shape[0]
            dhidden_states = (
                act_hidden.new_zeros((ctx.total_tokens, act_hidden.shape[-1])) if hidden_requires_grad else None
            )
            dvocab_weights = torch.zeros_like(vocab_weights) if vocab_requires_grad else None
            if act_n > 0:
                act_dlp = dlog_probs.index_select(0, active_idx) if dlog_probs is not None else None
                act_dent = dentropy.index_select(0, active_idx) if dentropy is not None else None
                act_dh = torch.empty_like(act_hidden) if hidden_requires_grad else None
                for chunk_start in range(0, act_n, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, act_n)
                    h, v = _fused_linear_for_ppo_bwd(
                        dlog_probs=act_dlp[chunk_start:chunk_end] if act_dlp is not None else None,
                        dentropy=act_dent[chunk_start:chunk_end] if act_dent is not None else None,
                        hidden_states=act_hidden[chunk_start:chunk_end],
                        vocab_weights=vocab_weights,
                        input_ids=act_ids[chunk_start:chunk_end],
                        temperature=temperature,
                    )
                    if act_dh is not None:
                        act_dh[chunk_start:chunk_end] = h
                    if dvocab_weights is not None:
                        dvocab_weights += v
                if dhidden_states is not None and act_dh is not None:
                    dhidden_states.index_copy_(0, active_idx, act_dh)
            hidden_size = act_hidden.shape[-1]
        else:
            hidden_states, vocab_weights, input_ids = ctx.saved_tensors
            T = hidden_states.shape[0]
            dhidden_states = torch.zeros_like(hidden_states) if hidden_requires_grad else None
            dvocab_weights = torch.zeros_like(vocab_weights) if vocab_requires_grad else None

            # Perform backward one chunk at a time
            for chunk_start in range(0, T, chunk_size):
                chunk_end = min(chunk_start + chunk_size, T)
                chunk_dlog_probs = dlog_probs[chunk_start:chunk_end] if dlog_probs is not None else None
                chunk_dentropy = dentropy[chunk_start:chunk_end] if dentropy is not None else None

                h, v = _fused_linear_for_ppo_bwd(
                    dlog_probs=chunk_dlog_probs,
                    dentropy=chunk_dentropy,
                    hidden_states=hidden_states[chunk_start:chunk_end],
                    vocab_weights=vocab_weights,
                    input_ids=input_ids[chunk_start:chunk_end],
                    temperature=temperature,
                )

                if dhidden_states is not None:
                    dhidden_states[chunk_start:chunk_end] += h
                if dvocab_weights is not None:
                    dvocab_weights += v
            hidden_size = hidden_states.shape[-1]

        # Cast the output back to the original input dimension
        if orig_ndim == 3 and dhidden_states is not None:
            dhidden_states = dhidden_states.view(orig_batch_size, -1, hidden_size)

        return (
            dhidden_states,  # hidden_states
            dvocab_weights,  # vocab_weights
            None,  # input_ids
            None,  # temperature
            None,  # chunk_size
            None,  # active_mask
            None,  # compute_entropy
        )


def _fused_linear_for_ppo_topk_fwd(
    hidden_states: torch.FloatTensor,
    vocab_weights: torch.FloatTensor,
    input_ids: torch.LongTensor,
    topk_ids: torch.LongTensor,
    temperature: float = 1.0,
    compute_entropy: bool = True,
) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """Chunk forward returning sampled log_probs, entropy, and top-K head log_probs in FP32.

    Args:
        hidden_states (torch.FloatTensor): Chunk hidden states of shape ``(chunk, hidden_dim)``.
        vocab_weights (torch.FloatTensor): LM head weight of shape ``(vocab_size, hidden_dim)``.
        input_ids (torch.LongTensor): Target token IDs of shape ``(chunk,)``.
        topk_ids (torch.LongTensor): Top-K token IDs of shape ``(chunk, K)``; negative entries
            mark prompt/padding positions and produce ``0.0`` head log-probs.
        temperature (float): Logit scaling temperature. Defaults to ``1.0``.
        compute_entropy (bool): Whether to compute token entropy. When ``False``, skips FP32
            ``probs`` allocation and returns zero entropy. Defaults to ``True``.

    Returns:
        tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]: ``(token_log_probs, entropy, head_log_probs)``
            with shapes ``(chunk,)``, ``(chunk,)``, and ``(chunk, K)``.
    """
    logits = (hidden_states @ vocab_weights.t()) / temperature
    orig_dtype = logits.dtype
    logits = logits.to(torch.float32)

    lse = torch.logsumexp(logits, dim=-1)
    if compute_entropy:
        probs = torch.exp(logits - lse.unsqueeze(-1))
        entropy = (lse - torch.sum(probs * logits, dim=-1)).to(orig_dtype)
    else:
        entropy = hidden_states.new_zeros(hidden_states.shape[0], dtype=orig_dtype)

    token_logits = logits.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_logits - lse

    # Purely vectorized gather + mask avoids per-chunk GPU->CPU .any() synchronization.
    valid_topk = topk_ids >= 0
    safe_topk = topk_ids.clamp(min=0)
    gathered = logits.gather(-1, safe_topk) - lse.unsqueeze(-1)
    head_log_probs = torch.where(valid_topk, gathered, torch.zeros_like(gathered))

    return token_log_probs, entropy, head_log_probs


def _fused_linear_for_ppo_topk_bwd(
    dlog_probs: Optional[torch.FloatTensor],
    dentropy: Optional[torch.FloatTensor],
    dhead_log_probs: Optional[torch.FloatTensor],
    hidden_states: torch.FloatTensor,
    vocab_weights: torch.FloatTensor,
    input_ids: torch.LongTensor,
    topk_ids: torch.LongTensor,
    temperature: float = 1.0,
) -> tuple[torch.FloatTensor, torch.FloatTensor]:
    """Chunk backward accumulating gradients from log_probs, entropy, and top-K head_log_probs.

    Args:
        dlog_probs (Optional[torch.FloatTensor]): Upstream grad wrt ``log_probs`` of shape ``(chunk,)``.
        dentropy (Optional[torch.FloatTensor]): Upstream grad wrt ``entropy`` of shape ``(chunk,)``.
        dhead_log_probs (Optional[torch.FloatTensor]): Upstream grad wrt ``head_log_probs`` of shape ``(chunk, K)``.
        hidden_states (torch.FloatTensor): Chunk hidden states of shape ``(chunk, hidden_dim)``.
        vocab_weights (torch.FloatTensor): LM head weight of shape ``(vocab_size, hidden_dim)``.
        input_ids (torch.LongTensor): Target token IDs of shape ``(chunk,)``.
        topk_ids (torch.LongTensor): Top-K token IDs of shape ``(chunk, K)``; negative IDs ignored.
        temperature (float): Logit scaling temperature. Defaults to ``1.0``.

    Returns:
        tuple[torch.FloatTensor, torch.FloatTensor]: ``(dhidden_states, dvocab_weights)``.
    """
    logits = (hidden_states @ vocab_weights.t()) / temperature
    orig_dtype = logits.dtype
    logits = logits.to(torch.float32)

    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    probs = torch.exp(logits - lse)
    dlogits = torch.zeros_like(logits)

    if dlog_probs is not None:
        dlp = dlog_probs.to(torch.float32).unsqueeze(-1)
        dlogits.scatter_add_(-1, input_ids.unsqueeze(-1), dlp)
        dlogits -= dlp * probs

    if dhead_log_probs is not None:
        valid_topk = topk_ids >= 0
        dh = torch.where(
            valid_topk,
            dhead_log_probs.to(torch.float32),
            torch.zeros_like(dhead_log_probs, dtype=torch.float32),
        )
        dlogits.scatter_add_(-1, topk_ids.clamp(min=0), dh)
        dlogits -= dh.sum(dim=-1, keepdim=True) * probs

    if dentropy is not None:
        log_probs_full = logits - lse
        entropy = lse.squeeze(-1) - torch.sum(probs * logits, dim=-1)
        dlogits += probs * (log_probs_full + entropy.unsqueeze(-1)) * (-dentropy.to(torch.float32).unsqueeze(-1))

    dlogits = dlogits.to(orig_dtype) / temperature
    dhidden_states = dlogits @ vocab_weights
    dvocab_weights = dlogits.t() @ hidden_states
    return dhidden_states, dvocab_weights


class FusedLinearForPPOWithTopKFunction(torch.autograd.Function):
    """Chunked LM head autograd Function computing sampled log_probs, entropy, and top-K head_log_probs."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.FloatTensor,
        vocab_weights: torch.FloatTensor,
        input_ids: torch.LongTensor,
        topk_ids: torch.LongTensor,
        temperature: float = 1.0,
        chunk_size: int = 512,
        active_mask: Optional[torch.Tensor] = None,
        compute_entropy: bool = True,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        ctx.set_materialize_grads(False)
        orig_ndim = hidden_states.ndim
        assert orig_ndim in (2, 3), f"Invalid hidden_states shape, received {hidden_states.shape}"

        orig_batch_size = -1
        hidden_requires_grad = hidden_states.requires_grad
        vocab_requires_grad = vocab_weights.requires_grad
        if orig_ndim == 3:
            assert input_ids.ndim == 2, f"input_ids shape doesn't match, {hidden_states.shape} {input_ids.shape}"
            assert topk_ids.ndim == 3, f"topk_ids shape doesn't match, {hidden_states.shape} {topk_ids.shape}"
            orig_batch_size = hidden_states.shape[0]
            hidden_states = hidden_states.flatten(0, 1)
            input_ids = input_ids.flatten(0, 1)
            topk_ids = topk_ids.flatten(0, 1)

        total_tokens = hidden_states.shape[0]
        k_width = topk_ids.shape[-1]
        output_requires_grad = hidden_requires_grad or vocab_requires_grad
        log_probs = torch.zeros(total_tokens, device=hidden_states.device, dtype=torch.float32, requires_grad=output_requires_grad)
        entropy = hidden_states.new_zeros(total_tokens, requires_grad=output_requires_grad)
        head_log_probs = torch.zeros(
            (total_tokens, k_width), device=hidden_states.device, dtype=torch.float32, requires_grad=output_requires_grad
        )

        active_idx: Optional[torch.Tensor] = None
        if active_mask is not None:
            flat_mask = active_mask.reshape(-1)
            assert flat_mask.shape[0] == total_tokens, f"active_mask len {flat_mask.shape[0]} != total_tokens {total_tokens}"
            active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            act_n = int(active_idx.numel())
            act_hidden = hidden_states.index_select(0, active_idx)
            act_ids = input_ids.index_select(0, active_idx)
            act_topk = topk_ids.index_select(0, active_idx)
            if act_n > 0:
                act_lp = torch.empty(act_n, device=hidden_states.device, dtype=torch.float32)
                act_ent = hidden_states.new_empty(act_n)
                act_head = torch.empty((act_n, k_width), device=hidden_states.device, dtype=torch.float32)
                for chunk_start in range(0, act_n, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, act_n)
                    c_lp, c_ent, c_head = _fused_linear_for_ppo_topk_fwd(
                        hidden_states=act_hidden[chunk_start:chunk_end],
                        vocab_weights=vocab_weights,
                        input_ids=act_ids[chunk_start:chunk_end],
                        topk_ids=act_topk[chunk_start:chunk_end],
                        temperature=temperature,
                        compute_entropy=compute_entropy,
                    )
                    act_lp[chunk_start:chunk_end] = c_lp
                    act_ent[chunk_start:chunk_end] = c_ent
                    act_head[chunk_start:chunk_end] = c_head
                log_probs.index_copy_(0, active_idx, act_lp)
                entropy.index_copy_(0, active_idx, act_ent)
                head_log_probs.index_copy_(0, active_idx, act_head)
            ctx.save_for_backward(act_hidden, vocab_weights, act_ids, act_topk, active_idx)
        else:
            for chunk_start in range(0, total_tokens, chunk_size):
                chunk_end = min(chunk_start + chunk_size, total_tokens)
                c_lp, c_ent, c_head = _fused_linear_for_ppo_topk_fwd(
                    hidden_states=hidden_states[chunk_start:chunk_end],
                    vocab_weights=vocab_weights,
                    input_ids=input_ids[chunk_start:chunk_end],
                    topk_ids=topk_ids[chunk_start:chunk_end],
                    temperature=temperature,
                    compute_entropy=compute_entropy,
                )
                log_probs[chunk_start:chunk_end] = c_lp
                entropy[chunk_start:chunk_end] = c_ent
                head_log_probs[chunk_start:chunk_end] = c_head
            ctx.save_for_backward(hidden_states, vocab_weights, input_ids, topk_ids)

        if orig_ndim == 3:
            log_probs = log_probs.view(orig_batch_size, -1)
            entropy = entropy.view(orig_batch_size, -1)
            head_log_probs = head_log_probs.view(orig_batch_size, -1, k_width)

        ctx.orig_batch_size = orig_batch_size
        ctx.orig_ndim = orig_ndim
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        ctx.total_tokens = total_tokens
        ctx.hidden_requires_grad = hidden_requires_grad
        ctx.vocab_requires_grad = vocab_requires_grad
        ctx.has_active_idx = active_idx is not None
        return log_probs, entropy, head_log_probs

    @staticmethod
    def backward(
        ctx,
        dlog_probs: Optional[torch.FloatTensor],
        dentropy: Optional[torch.FloatTensor],
        dhead_log_probs: Optional[torch.FloatTensor],
    ):
        assert dlog_probs is not None or dentropy is not None or dhead_log_probs is not None
        orig_batch_size = ctx.orig_batch_size
        orig_ndim = ctx.orig_ndim
        temperature = ctx.temperature
        chunk_size = ctx.chunk_size
        hidden_requires_grad = ctx.hidden_requires_grad
        vocab_requires_grad = ctx.vocab_requires_grad

        if orig_ndim == 3:
            if dlog_probs is not None:
                dlog_probs = dlog_probs.flatten()
            if dentropy is not None:
                dentropy = dentropy.flatten()
            if dhead_log_probs is not None:
                dhead_log_probs = dhead_log_probs.flatten(0, 1)

        if ctx.has_active_idx:
            act_hidden, vocab_weights, act_ids, act_topk, active_idx = ctx.saved_tensors
            act_n = act_hidden.shape[0]
            dhidden_states = (
                act_hidden.new_zeros((ctx.total_tokens, act_hidden.shape[-1])) if hidden_requires_grad else None
            )
            dvocab_weights = torch.zeros_like(vocab_weights) if vocab_requires_grad else None
            if act_n > 0:
                act_dlp = dlog_probs.index_select(0, active_idx) if dlog_probs is not None else None
                act_dent = dentropy.index_select(0, active_idx) if dentropy is not None else None
                act_dhead = dhead_log_probs.index_select(0, active_idx) if dhead_log_probs is not None else None
                act_dh = torch.empty_like(act_hidden) if hidden_requires_grad else None
                for chunk_start in range(0, act_n, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, act_n)
                    h_grad, w_grad = _fused_linear_for_ppo_topk_bwd(
                        dlog_probs=act_dlp[chunk_start:chunk_end] if act_dlp is not None else None,
                        dentropy=act_dent[chunk_start:chunk_end] if act_dent is not None else None,
                        dhead_log_probs=act_dhead[chunk_start:chunk_end] if act_dhead is not None else None,
                        hidden_states=act_hidden[chunk_start:chunk_end],
                        vocab_weights=vocab_weights,
                        input_ids=act_ids[chunk_start:chunk_end],
                        topk_ids=act_topk[chunk_start:chunk_end],
                        temperature=temperature,
                    )
                    if act_dh is not None:
                        act_dh[chunk_start:chunk_end] = h_grad
                    if dvocab_weights is not None:
                        dvocab_weights += w_grad
                if dhidden_states is not None and act_dh is not None:
                    dhidden_states.index_copy_(0, active_idx, act_dh)
            hidden_dim = act_hidden.shape[-1]
        else:
            hidden_states, vocab_weights, input_ids, topk_ids = ctx.saved_tensors
            total_tokens = hidden_states.shape[0]
            dhidden_states = torch.zeros_like(hidden_states) if hidden_requires_grad else None
            dvocab_weights = torch.zeros_like(vocab_weights) if vocab_requires_grad else None

            for chunk_start in range(0, total_tokens, chunk_size):
                chunk_end = min(chunk_start + chunk_size, total_tokens)
                c_dlp = dlog_probs[chunk_start:chunk_end] if dlog_probs is not None else None
                c_dent = dentropy[chunk_start:chunk_end] if dentropy is not None else None
                c_dhead = dhead_log_probs[chunk_start:chunk_end] if dhead_log_probs is not None else None

                # Skip prompt/padding chunks where all upstream gradients are identically zero.
                has_lp = c_dlp is not None and bool(torch.any(c_dlp != 0).item())
                has_ent = c_dent is not None and bool(torch.any(c_dent != 0).item())
                has_head = c_dhead is not None and bool(torch.any(c_dhead != 0).item())
                if not (has_lp or has_ent or has_head):
                    continue

                h_grad, w_grad = _fused_linear_for_ppo_topk_bwd(
                    dlog_probs=c_dlp if has_lp else None,
                    dentropy=c_dent if has_ent else None,
                    dhead_log_probs=c_dhead if has_head else None,
                    hidden_states=hidden_states[chunk_start:chunk_end],
                    vocab_weights=vocab_weights,
                    input_ids=input_ids[chunk_start:chunk_end],
                    topk_ids=topk_ids[chunk_start:chunk_end],
                    temperature=temperature,
                )
                if dhidden_states is not None:
                    dhidden_states[chunk_start:chunk_end] += h_grad
                if dvocab_weights is not None:
                    dvocab_weights += w_grad
            hidden_dim = hidden_states.shape[-1]

        if orig_ndim == 3 and dhidden_states is not None:
            dhidden_states = dhidden_states.view(orig_batch_size, -1, hidden_dim)

        return (dhidden_states, dvocab_weights, None, None, None, None, None, None)


class FusedLinearForPPO(torch.nn.Module):
    def __init__(self, chunk_size: int = 512, impl_backend: str = "torch"):
        super().__init__()

        if impl_backend not in ("torch", "liger"):
            raise ValueError(f"Unsupported FusedLinearForPPO backend: {impl_backend}. Choose 'torch' or 'liger'.")
        self.chunk_size = chunk_size
        self.impl_backend = impl_backend

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        vocab_weights: torch.FloatTensor,
        input_ids: torch.LongTensor,
        temperature: float = 1.0,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        input_ids = input_ids.to(torch.int64)
        from verl.trainer.ppo.score_centering import get_active_score_centering_context

        sc_ctx = get_active_score_centering_context()
        if sc_ctx is not None and sc_ctx.topk_ids is not None:
            topk_ids = sc_ctx.topk_ids.to(device=hidden_states.device, dtype=torch.int64)
            active_mask = (
                sc_ctx.active_mask.to(device=hidden_states.device, dtype=torch.bool)
                if sc_ctx.active_mask is not None
                else None
            )
            log_probs, entropy, head_log_probs = FusedLinearForPPOWithTopKFunction.apply(
                hidden_states,
                vocab_weights,
                input_ids,
                topk_ids,
                temperature,
                self.chunk_size,
                active_mask,
                sc_ctx.compute_entropy,
            )
            sc_ctx.head_log_probs = head_log_probs
            return log_probs, entropy

        if sc_ctx is not None and sc_ctx.active_mask is not None:
            active_mask = sc_ctx.active_mask.to(device=hidden_states.device, dtype=torch.bool)
            return FusedLinearForPPOFunction.apply(
                hidden_states,
                vocab_weights,
                input_ids,
                temperature,
                self.chunk_size,
                active_mask,
                sc_ctx.compute_entropy,
            )

        if self.impl_backend == "torch" or _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY is None:
            return FusedLinearForPPOFunction.apply(
                hidden_states,
                vocab_weights,
                input_ids,
                temperature,
                self.chunk_size,
            )

        if hidden_states.ndim not in (2, 3):
            raise ValueError(f"hidden_states must be 2D or 3D, got shape {tuple(hidden_states.shape)}")
        if input_ids.shape != hidden_states.shape[:-1]:
            raise ValueError(
                f"input_ids shape {tuple(input_ids.shape)} must match hidden_states shape "
                f"{tuple(hidden_states.shape[:-1])}"
            )

        output_shape = input_ids.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        input_ids = input_ids.reshape(-1)

        nll, entropy = _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY.apply(
            hidden_states,
            vocab_weights,
            input_ids,
            temperature,
            -100,
            1,
            True,
        )
        log_probs = -nll

        return log_probs.reshape(output_shape), entropy.reshape(output_shape)
