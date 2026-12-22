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
from collections import Counter, defaultdict
from collections.abc import Mapping
import math
from typing import Any

import numpy as np
import torch

from verl.protocol import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.trainer.ppo.v1.replay_buffer import DAPO_FILTERED_REWARD_COUNTS_KEY


class MetricsAggregator:
    """
    Combine per-iteration training metrics collected within a single ``parameter_sync_step`` cycle.
    Adapted from ``verl.experimental.fully_async_policy.detach_utils.MetricsAggregator`.
    """

    def __init__(self):
        self.metric_values: dict[str, list[float]] = defaultdict(list)
        self.metric_weights: dict[str, list[int]] = defaultdict(list)
        self.dict_metrics: dict[str, Counter] = defaultdict(Counter)
        self.step_count = 0
        self.aggregation_rules = self._init_aggregation_rules()

    def _init_aggregation_rules(self) -> dict[str, list[str]]:
        return {
            "sum": [
                "training/off_policy/evicted_samples",
                "validation/off_policy/evicted_samples",
                "training/filter_groups/evicted_samples",
                "validation/filter_groups/evicted_samples",
                "training/filter_groups/discarded_surplus_samples",
                "validation/filter_groups/discarded_surplus_samples",
                "training/rollout_failure/evicted_samples",
                "validation/rollout_failure/evicted_samples",
            ],
            "last": [
                "training/global_step",
                "training/rollout_probs_diff_valid",
            ],
        }

    def add_step_metrics(self, metrics: dict[str, Any], sample_count: int = 0):
        """Record one iteration's metrics."""
        self.step_count += 1
        for key, value in metrics.items():
            if isinstance(value, bool):
                continue
            if key == DAPO_FILTERED_REWARD_COUNTS_KEY and isinstance(value, dict):
                self.dict_metrics[key].update(value)
                continue
            if isinstance(value, int | float | np.number):
                self.metric_values[key].append(float(value))
                self.metric_weights[key].append(self._get_metric_weight(key, metrics, sample_count))
            elif isinstance(value, torch.Tensor) and value.numel() == 1:
                self.metric_values[key].append(float(value.item()))
                self.metric_weights[key].append(self._get_metric_weight(key, metrics, sample_count))

    def _get_metric_weight(self, metric_name: str, metrics: dict[str, Any], sample_count: int) -> int:
        """Return the sample weight used when reducing per-iteration average metrics."""
        if metric_name.endswith("/off_policy/evicted_samples_staleness/mean"):
            prefix = metric_name.rsplit("_staleness/mean", 1)[0]
            evicted_samples = metrics.get(prefix, sample_count)
            if isinstance(evicted_samples, torch.Tensor):
                return int(evicted_samples.item()) if evicted_samples.numel() == 1 else sample_count
            if isinstance(evicted_samples, int | float | np.number):
                return int(evicted_samples)
        return sample_count

    def _get_aggregation_type(self, metric_name: str) -> str:
        for agg_type, metric_list in self.aggregation_rules.items():
            if metric_name in metric_list:
                return agg_type

        metric_lower = metric_name.lower()
        if metric_lower.endswith("/lr") or metric_lower.endswith("_lr") or metric_lower == "lr":
            return "last"
        if "timing_s/" in metric_lower or "timing_per_token_ms/" in metric_lower:
            return "time_sum"
        if any(keyword in metric_lower for keyword in ["max", "maximum"]):
            return "max"
        if any(keyword in metric_lower for keyword in ["min", "minimum"]):
            return "min"
        if any(keyword in metric_lower for keyword in ["sum", "total"]):
            return "sum"
        if any(keyword in metric_lower for keyword in ["weighted_avg", "mean", "avg", "average"]):
            return "weighted_avg"
        return "weighted_avg"

    def _aggregate_single_metric(self, metric_name: str, values: list[float]) -> float:
        if not values:
            return 0.0

        agg_type = self._get_aggregation_type(metric_name)
        if agg_type == "last":
            return values[-1]
        if agg_type == "weighted_avg":
            weights = self.metric_weights[metric_name]
            if len(values) != len(weights) or sum(weights) == 0:
                return sum(values) / len(values)
            weighted_sum = sum(v * c for v, c in zip(values, weights, strict=False))
            return weighted_sum / sum(weights)
        if agg_type in ("sum", "time_sum"):
            return sum(values)
        if agg_type == "max":
            return max(values)
        if agg_type == "min":
            return min(values)
        return sum(values) / len(values)

    def get_aggregated_metrics(self) -> dict[str, Any]:
        if self.step_count == 0:
            return {}
        aggregated = {name: self._aggregate_single_metric(name, values) for name, values in self.metric_values.items()}
        for name, counter in self.dict_metrics.items():
            if counter:
                aggregated[name] = dict(counter)
        return self._special_metrics_aggregate(aggregated)

    def _special_metrics_aggregate(self, aggregated: dict[str, Any]) -> dict[str, Any]:
        """Recompute derived metrics that cannot be reduced from their per-iteration values."""
        if {"global_seqlen/minmax_diff", "global_seqlen/max", "global_seqlen/min"}.issubset(aggregated):
            aggregated["global_seqlen/minmax_diff"] = aggregated["global_seqlen/max"] - aggregated["global_seqlen/min"]

        return aggregated

    def reset(self):
        self.metric_values.clear()
        self.metric_weights.clear()
        self.dict_metrics.clear()
        self.step_count = 0


def _apply_turn_reward_overrides(
    scores: torch.Tensor,
    *,
    final_data: DataProto,
    row_to_local_index: list[int],
    turn_reward_override: torch.Tensor,
    norm_adv_by_std_in_grpo: bool,
    adv_floor: float = -1.0,
    metrics: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Override per-turn advantages only for turns with a finite ``turn_reward_override`` (e.g. ``0.0``).

    Other turns in the same trajectory keep their normal trajectory-level advantage unchanged.
    For an overridden turn with effective reward $r_{\\text{ov}}$ belonging to prompt group ``uid``,
    its group-relative override advantage uses the group mean $\\mu_{\\text{uid}}$ (and, when
    ``norm_adv_by_std_in_grpo=True``, the bounded denominator
    $\\sigma(\\text{group} \\cup \\{r_{\\text{ov}}\\})$ so tight or zero-variance groups can never
    explode), clamped to ``[adv_floor, 0.0]`` (default ``[-1.0, 0.0]``) so a few invalid turns do
    not dominate step ``grad_norm`` or trigger excessive clipping while still strictly blocking any
    positive advantage. Taking ``min(adv_traj, bounded_override)`` preserves any stricter
    full-trajectory penalty (e.g., zero-applied short-circuit).

    Args:
        scores (torch.Tensor): Scattered per-row trajectory advantages, shape ``(num_rows,)``.
        final_data (DataProto): Session-level final rows passed through ``compute_advantage``.
        row_to_local_index (list[int]): Mapping from batch row index to ``final_data`` session index.
        turn_reward_override (torch.Tensor): Per-row float tensor (``NaN`` = normal turn, finite =
            override effective reward for that single turn), shape ``(num_rows,)``.
        norm_adv_by_std_in_grpo (bool): Whether GRPO std normalization is enabled.
        adv_floor (float): Lower bound on the single-turn override advantage before taking
            ``min`` with ``adv_traj``. Defaults to ``-1.0``.
        metrics (dict[str, Any] | None): Optional metrics dictionary updated with override diagnostics.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Updated per-row scalar advantages of shape ``(num_rows,)``.
    """
    overrides = turn_reward_override.to(device=scores.device, dtype=scores.dtype).reshape(-1)
    finite_mask = torch.isfinite(overrides)
    num_rows = int(scores.numel())
    num_overridden = int(finite_mask.sum().item())
    if metrics is not None:
        metrics["adv/turn_override_count"] = float(num_overridden)
        metrics["adv/turn_override_frac"] = float(num_overridden) / float(max(num_rows, 1))
    if num_overridden == 0:
        return scores

    session_rewards = final_data.batch["token_level_rewards"].sum(dim=-1).to(device=scores.device, dtype=scores.dtype)
    final_uids = final_data.non_tensor_batch["uid"]
    uid_to_rewards: dict[Any, list[torch.Tensor]] = defaultdict(list)
    for local_idx, uid_val in enumerate(final_uids):
        uid_to_rewards[uid_val].append(session_rewards[local_idx])

    uid_to_group_tensor: dict[Any, torch.Tensor] = {
        uid_val: torch.stack(vals) for uid_val, vals in uid_to_rewards.items()
    }
    uid_to_mean: dict[Any, torch.Tensor] = {
        uid_val: vals.mean() for uid_val, vals in uid_to_group_tensor.items()
    }

    updated = scores.clone()
    override_indices = torch.nonzero(finite_mask, as_tuple=False).reshape(-1).tolist()
    applied_advs: list[float] = []
    for row_idx in override_indices:
        local_idx = row_to_local_index[row_idx]
        uid_val = final_uids[local_idx]
        group_vals = uid_to_group_tensor[uid_val]
        group_mean = uid_to_mean[uid_val]
        ov_val = overrides[row_idx]
        if norm_adv_by_std_in_grpo:
            extended = torch.cat([group_vals, ov_val.unsqueeze(0)], dim=0)
            # Including the override value in the scale denominator bounds the standardized penalty
            # even when clean trajectories in the group have near-zero variance.
            denom = extended.std(unbiased=True) if extended.numel() > 1 else torch.ones_like(group_mean)
            raw_adv = (ov_val - group_mean) / (denom + 1e-6)
        else:
            raw_adv = ov_val - group_mean
        bounded_override = torch.clamp(raw_adv, min=adv_floor, max=0.0)
        clamped = torch.minimum(scores[row_idx], bounded_override)
        updated[row_idx] = clamped
        applied_advs.append(float(clamped.item()))

    if metrics is not None and applied_advs:
        metrics["adv/turn_override_adv_mean"] = float(sum(applied_advs)) / float(len(applied_advs))
    return updated


def _config_bool(config: Any, key: str, default: bool = False) -> bool:
    """Safely read a boolean flag from a mapping or attribute-style config object.

    Args:
        config (Any): Algorithm config (``DictConfig``, ``dict``, dataclass, or ``None``).
        key (str): Flag name to inspect.
        default (bool): Value returned when ``config`` is ``None`` or lacks ``key``.
            Defaults to ``False``.

    Returns:
        bool: Resolved boolean flag value.
    """
    if config is None:
        return default
    if isinstance(config, Mapping):
        return bool(config.get(key, default))
    getter = getattr(config, "get", None)
    if callable(getter):
        return bool(getter(key, default))
    return bool(getattr(config, key, default))


def _config_nonpositive_float(config: Any, key: str, default: float = -1.0) -> float:
    """Safely read and validate a finite non-positive float from a mapping or attribute-style config.

    Args:
        config (Any): Algorithm config (``DictConfig``, ``dict``, dataclass, or ``None``).
        key (str): Parameter name to inspect.
        default (float): Fallback value when ``config`` is ``None`` or lacks ``key``.
            Defaults to ``-1.0``.

    Returns:
        float: Validated finite float ``<= 0.0``.

    Raises:
        ValueError: If the configured value is a ``bool``, non-numeric, non-finite, or ``> 0.0``.
    """
    raw: Any = default
    if config is not None:
        if isinstance(config, Mapping):
            raw = config.get(key, default)
        else:
            getter = getattr(config, "get", None)
            raw = getter(key, default) if callable(getter) else getattr(config, key, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be a finite float <= 0.0, got {raw!r}")
    value = float(raw)
    if not math.isfinite(value) or value > 0.0:
        raise ValueError(f"{key} must be a finite float <= 0.0, got {raw!r}")
    return value


def _config_optional_positive_float(config: Any, key: str) -> float | None:
    """Safely read and validate an optional finite positive float from a config object.

    Args:
        config (Any): Algorithm config (``DictConfig``, ``dict``, dataclass, or ``None``).
        key (str): Parameter name to inspect.

    Returns:
        float | None: Validated finite float ``> 0.0``, or ``None`` when unset/null.

    Raises:
        ValueError: If the configured value is a ``bool``, non-numeric, non-finite, or ``<= 0.0``.
    """
    raw: Any = None
    if config is not None:
        if isinstance(config, Mapping):
            raw = config.get(key, None)
        else:
            getter = getattr(config, "get", None)
            raw = getter(key, None) if callable(getter) else getattr(config, key, None)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be a finite float > 0.0 or None, got {raw!r}")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{key} must be a finite float > 0.0 or None, got {raw!r}")
    return value


def _compute_chunk_grpo_advantages(
    *,
    batch_keys: list[str],
    chunk_ids: torch.Tensor,
    chunk_rewards: torch.Tensor,
    norm_adv_by_std_in_grpo: bool,
    norm_adv_by_global_std_in_grpo: bool = False,
    epsilon: float = 1e-6,
    metrics: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[tuple[str, int], torch.Tensor], list[tuple[str, int] | None], float | None]:
    """Compute Chunk-Level GRPO advantages grouped by ``(uid, chunk_id)`` and broadcast within each chunk.

    Each unique ``(uid, session_id, chunk_id)`` unit contributes exactly one scalar reward to its
    ``(uid, chunk_id)`` group mean and standard deviation, preventing multi-turn retries inside one
    chunk from skewing the baseline. Synthetic padding rows (``chunk_id < 0`` or non-finite
    ``chunk_reward``) are excluded from all group statistics and assigned ``0.0`` advantage.

    Args:
        batch_keys (list[str]): TransferQueue keys formatted as ``"{uid}_{session_id}_{turn_idx}"``.
        chunk_ids (torch.Tensor): Per-row integer chunk IDs, shape ``(num_rows,)``.
        chunk_rewards (torch.Tensor): Per-row discounted chunk target returns $G_t$, shape ``(num_rows,)``.
        norm_adv_by_std_in_grpo (bool): Whether to divide centered chunk rewards by each group's own
            unbiased std. Mutually exclusive with ``norm_adv_by_global_std_in_grpo``.
        norm_adv_by_global_std_in_grpo (bool): Whether to divide centered chunk rewards across all
            multi-unit groups by a single batch-global RMS std (Dr.GRPO relative weighting with unit
            advantage RMS). Mutually exclusive with ``norm_adv_by_std_in_grpo``. Defaults to ``False``.
        epsilon (float): Numerical stability floor added to std denominator. Defaults to ``1e-6``.
        metrics (dict[str, Any] | None): Optional metrics dictionary populated with chunk GRPO diagnostics.
            Defaults to ``None``.

    Returns:
        tuple[torch.Tensor, dict[tuple[str, int], torch.Tensor], list[tuple[str, int] | None], float | None]:
            ``(row_advantages, chunk_group_tensors, row_group_keys, global_centered_std)`` where
            ``row_advantages`` has shape ``(num_rows,)`` on ``chunk_rewards.device``/``dtype`` and
            ``global_centered_std`` is the scalar global denominator when
            ``norm_adv_by_global_std_in_grpo=True`` (otherwise ``None``).

    Raises:
        ValueError: If both std normalization modes are enabled, dtypes/lengths are invalid,
            ``batch_keys`` are malformed, any non-padding row (``chunk_id >= 0``) has a non-finite
            ``chunk_reward``, or turns within the same ``(uid, session_id, chunk_id)`` report
            conflicting ``chunk_reward`` values.
    """
    if norm_adv_by_std_in_grpo and norm_adv_by_global_std_in_grpo:
        raise ValueError("norm_adv_by_std_in_grpo and norm_adv_by_global_std_in_grpo cannot both be True")
    if chunk_ids.is_floating_point() or chunk_ids.dtype == torch.bool:
        raise ValueError(f"chunk_id tensor must have an integer dtype (not bool/float), got {chunk_ids.dtype}")
    if chunk_rewards.dtype == torch.bool:
        raise ValueError(f"chunk_reward tensor must be numeric (not bool), got {chunk_rewards.dtype}")

    cid_flat = chunk_ids.reshape(-1)
    rew_flat = (
        chunk_rewards.reshape(-1)
        if chunk_rewards.is_floating_point()
        else chunk_rewards.reshape(-1).to(dtype=torch.float32)
    )
    num_rows = len(batch_keys)
    if int(cid_flat.numel()) != num_rows or int(rew_flat.numel()) != num_rows:
        raise ValueError(
            f"Chunk tensor length mismatch: batch_keys={num_rows}, "
            f"chunk_ids={int(cid_flat.numel())}, chunk_rewards={int(rew_flat.numel())}"
        )

    device = rew_flat.device
    dtype = rew_flat.dtype
    cid_list = cid_flat.detach().cpu().tolist()
    rew_list = rew_flat.detach().cpu().tolist()

    unit_rewards: dict[tuple[str, str, int], float] = {}
    row_unit_keys: list[tuple[str, str, int] | None] = [None] * num_rows
    row_group_keys: list[tuple[str, int] | None] = [None] * num_rows

    for i, key in enumerate(batch_keys):
        if not isinstance(key, str):
            raise ValueError(f"batch_keys[{i}] must be str, got {type(key).__name__} ({key!r})")
        fields = key.rsplit("_", 2)
        if len(fields) != 3 or not fields[0] or not fields[1]:
            raise ValueError(
                f"Unexpected batch_key format (expected '{{uid}}_{{session_id}}_{{turn_idx}}'): {key!r}"
            )
        uid, session_id = fields[0], fields[1]
        cid = int(cid_list[i])
        rew = float(rew_list[i])
        if cid < 0:
            continue
        if not math.isfinite(rew):
            raise ValueError(
                f"Non-finite chunk_reward={rew!r} on non-padding row idx={i} key={key!r} chunk_id={cid}"
            )
        unit_key = (uid, session_id, cid)
        if unit_key in unit_rewards:
            if abs(unit_rewards[unit_key] - rew) > 1e-5:
                raise ValueError(
                    f"Inconsistent chunk_reward inside unit {unit_key}: "
                    f"{unit_rewards[unit_key]} vs {rew}"
                )
        else:
            unit_rewards[unit_key] = rew
        row_unit_keys[i] = unit_key
        row_group_keys[i] = (uid, cid)

    group_to_units: dict[tuple[str, int], list[tuple[str, str, int]]] = defaultdict(list)
    for unit_key in unit_rewards:
        uid, _, cid = unit_key
        group_to_units[(uid, cid)].append(unit_key)

    unit_advs: dict[tuple[str, str, int], float] = {}
    group_tensors: dict[tuple[str, int], torch.Tensor] = {}
    zero_var_groups = 0
    group_sizes: list[int] = []
    within_stds: list[float] = []
    centered_sq_sum = 0.0
    centered_unit_count = 0

    for group_key, units in group_to_units.items():
        vals = torch.tensor([unit_rewards[u] for u in units], dtype=dtype, device=device)
        group_tensors[group_key] = vals
        group_size = int(vals.numel())
        group_sizes.append(group_size)
        if group_size < 2:
            zero_var_groups += 1
            within_stds.append(0.0)
            for u in units:
                unit_advs[u] = 0.0
            continue
        mean_val = vals.mean()
        std_val = vals.std(unbiased=True)
        std_scalar = float(std_val.item())
        within_stds.append(std_scalar)
        if std_scalar <= 1e-8:
            zero_var_groups += 1
            centered_unit_count += group_size
            for u in units:
                unit_advs[u] = 0.0
            continue
        centered_vec = vals - mean_val
        if norm_adv_by_std_in_grpo:
            adv_vec = centered_vec / (std_val + epsilon)
        else:
            adv_vec = centered_vec
            if norm_adv_by_global_std_in_grpo:
                centered_sq_sum += float((centered_vec * centered_vec).sum().item())
                centered_unit_count += group_size
        for u, adv_val in zip(units, adv_vec.detach().cpu().tolist(), strict=True):
            unit_advs[u] = float(adv_val)

    global_centered_std: float | None = None
    if norm_adv_by_global_std_in_grpo:
        global_centered_std = (
            math.sqrt(centered_sq_sum / float(centered_unit_count)) if centered_unit_count > 0 else 0.0
        )
        if global_centered_std > 1e-8:
            denom = global_centered_std + epsilon
            for u in list(unit_advs.keys()):
                unit_advs[u] = unit_advs[u] / denom
        else:
            for u in list(unit_advs.keys()):
                unit_advs[u] = 0.0

    row_scores = torch.zeros(num_rows, dtype=dtype, device=device)
    valid_adv_abs: list[float] = []
    for i, unit_key in enumerate(row_unit_keys):
        if unit_key is not None:
            adv_f = unit_advs[unit_key]
            row_scores[i] = adv_f
            valid_adv_abs.append(abs(adv_f))

    if metrics is not None and group_sizes:
        num_groups = len(group_sizes)
        all_unit_rews = list(unit_rewards.values())
        metrics["adv/chunk_groups_total"] = float(num_groups)
        metrics["adv/chunk_zero_var_frac"] = float(zero_var_groups) / float(num_groups)
        metrics["adv/chunk_group_size_mean"] = float(sum(group_sizes)) / float(num_groups)
        metrics["adv/chunk_group_size_min"] = float(min(group_sizes))
        metrics["adv/chunk_reward_mean"] = float(sum(all_unit_rews)) / float(len(all_unit_rews))
        metrics["adv/chunk_reward_std_within_group"] = float(sum(within_stds)) / float(num_groups)
        if global_centered_std is not None:
            metrics["adv/chunk_global_centered_std"] = float(global_centered_std)
        if valid_adv_abs:
            metrics["adv/chunk_adv_abs_mean"] = float(sum(valid_adv_abs)) / float(len(valid_adv_abs))

    return row_scores, group_tensors, row_group_keys, global_centered_std


def _apply_chunk_turn_adv_deltas(
    scores: torch.Tensor,
    *,
    row_group_keys: list[tuple[str, int] | None],
    turn_adv_delta: torch.Tensor,
    metrics: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Add decoupled per-turn advantage deltas after chunk-level GRPO normalization.

    Deltas are applied strictly to non-padding rows (``row_group_keys[i] is not None``) without
    re-normalizing by within-group reward std, so auxiliary step-level penalties cannot be blown up
    when sibling QA returns tie and cannot leak to innocent sibling turns.

    Args:
        scores (torch.Tensor): Per-row scalar chunk advantages, shape ``(num_rows,)``.
        row_group_keys (list[tuple[str, int] | None]): Mapping from row index to ``(uid, chunk_id)`` or
            ``None`` for synthetic padding rows.
        turn_adv_delta (torch.Tensor): Per-row additive advantage delta tensor (``0.0`` = no adjustment),
            shape ``(num_rows,)``; must be numeric (not ``bool``) and finite on all non-padding rows.
        metrics (dict[str, Any] | None): Optional metrics dictionary updated with
            ``adv/turn_adv_delta_{count,frac,mean_nonzero,mean_abs}``. Defaults to ``None``.

    Returns:
        torch.Tensor: Updated per-row scalar advantages of shape ``(num_rows,)`` (``scores`` is not mutated).

    Raises:
        ValueError: If ``turn_adv_delta`` is ``bool``, has mismatched length, or contains ``NaN``/``±inf``
            on any non-padding row.
    """
    if turn_adv_delta.dtype == torch.bool:
        raise ValueError(f"turn_adv_delta must be numeric (not bool), got {turn_adv_delta.dtype}")
    deltas = turn_adv_delta.to(device=scores.device, dtype=scores.dtype).reshape(-1)
    if int(deltas.numel()) != int(scores.numel()):
        raise ValueError(
            f"turn_adv_delta length ({int(deltas.numel())}) does not match scores ({int(scores.numel())})"
        )
    valid_mask = torch.tensor([key is not None for key in row_group_keys], device=scores.device, dtype=torch.bool)
    if bool((valid_mask & ~torch.isfinite(deltas)).any().item()):
        raise ValueError(
            "turn_adv_delta contains NaN or +/-inf on a non-padding row; refusing to silently drop or zero it"
        )
    updated = scores.clone()
    updated[valid_mask] = updated[valid_mask] + deltas[valid_mask]
    if metrics is not None:
        valid_deltas = deltas[valid_mask]
        valid_count = int(valid_deltas.numel())
        nonzero = valid_deltas[valid_deltas != 0.0]
        nonzero_count = int(nonzero.numel())
        metrics["adv/turn_adv_delta_count"] = float(nonzero_count)
        metrics["adv/turn_adv_delta_frac"] = float(nonzero_count) / float(valid_count) if valid_count > 0 else 0.0
        metrics["adv/turn_adv_delta_mean_nonzero"] = (
            float(nonzero.mean().item()) if nonzero_count > 0 else 0.0
        )
        metrics["adv/turn_adv_delta_mean_abs"] = (
            float(valid_deltas.abs().mean().item()) if valid_count > 0 else 0.0
        )
    return updated


def _apply_chunk_turn_reward_overrides(
    scores: torch.Tensor,
    *,
    group_tensors: dict[tuple[str, int], torch.Tensor],
    row_group_keys: list[tuple[str, int] | None],
    turn_reward_override: torch.Tensor,
    norm_adv_by_std_in_grpo: bool,
    global_centered_std: float | None = None,
    adv_floor: float = -1.0,
    metrics: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Apply bounded single-turn negative overrides relative to each turn's own ``(uid, chunk_id)`` group.

    Args:
        scores (torch.Tensor): Per-row chunk advantages, shape ``(num_rows,)``.
        group_tensors (dict[tuple[str, int], torch.Tensor]): Deduplicated reward tensors per ``(uid, chunk_id)``.
        row_group_keys (list[tuple[str, int] | None]): Mapping from row index to ``(uid, chunk_id)`` or ``None``
            for synthetic padding rows.
        turn_reward_override (torch.Tensor): Per-row float tensor (``NaN`` = normal turn, finite = override
            effective reward such as ``0.0``), shape ``(num_rows,)``.
        norm_adv_by_std_in_grpo (bool): Whether GRPO std normalization is enabled.
        adv_floor (float): Lower clamp bound on the single-turn override advantage. Defaults to ``-1.0``.
        metrics (dict[str, Any] | None): Optional metrics dictionary updated with override diagnostics.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Updated per-row scalar advantages of shape ``(num_rows,)``.

    Raises:
        ValueError: If ``turn_reward_override`` length mismatches ``scores`` or contains ``±inf``.
    """
    if turn_reward_override.dtype == torch.bool:
        raise ValueError(f"turn_reward_override must be numeric (not bool), got {turn_reward_override.dtype}")
    overrides = turn_reward_override.to(device=scores.device, dtype=scores.dtype).reshape(-1)
    if int(overrides.numel()) != int(scores.numel()):
        raise ValueError(
            f"turn_reward_override length ({int(overrides.numel())}) does not match "
            f"scores length ({int(scores.numel())})"
        )
    if bool(torch.isinf(overrides).any().item()):
        raise ValueError(
            "turn_reward_override contains +/-inf; use NaN for normal turns and finite values for overrides"
        )
    finite_mask = torch.isfinite(overrides)
    valid_row_count = sum(1 for key in row_group_keys if key is not None)
    override_indices = [
        idx
        for idx in torch.nonzero(finite_mask, as_tuple=False).reshape(-1).tolist()
        if row_group_keys[idx] is not None
    ]
    num_overridden = len(override_indices)
    if metrics is not None:
        metrics["adv/turn_override_count"] = float(num_overridden)
        metrics["adv/turn_override_frac"] = float(num_overridden) / float(max(valid_row_count, 1))
    if num_overridden == 0:
        return scores

    updated = scores.clone()
    applied_advs: list[float] = []
    for row_idx in override_indices:
        group_key = row_group_keys[row_idx]
        assert group_key is not None
        group_vals = group_tensors[group_key]
        group_mean = group_vals.mean()
        ov_val = overrides[row_idx]
        if group_mean.item() <= ov_val.item():
            # Low-reward or 0-probe chunk where group_mean <= override reward (e.g. <= 0.0):
            # apply adv_floor directly so unparseable/truncated turns still get a bounded negative signal.
            bounded_override = torch.full_like(group_mean, adv_floor)
        else:
            if norm_adv_by_std_in_grpo:
                extended = torch.cat([group_vals, ov_val.unsqueeze(0)], dim=0)
                denom = extended.std(unbiased=True) if extended.numel() > 1 else torch.ones_like(group_mean)
                raw_adv = (ov_val - group_mean) / (denom + 1e-6)
            elif global_centered_std is not None and global_centered_std > 1e-8:
                raw_adv = (ov_val - group_mean) / (global_centered_std + 1e-6)
            else:
                raw_adv = ov_val - group_mean
            bounded_override = torch.clamp(raw_adv, min=adv_floor, max=0.0)
        clamped = torch.minimum(scores[row_idx], bounded_override)
        updated[row_idx] = clamped
        applied_advs.append(float(clamped.item()))

    if metrics is not None and applied_advs:
        metrics["adv/turn_override_adv_mean"] = float(sum(applied_advs)) / float(len(applied_advs))
    return updated


def compute_advantage_for_multi_trajectories(
    data: DataProto,
    batch_keys: list[str],
    adv_estimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Any = None,
    metrics: dict[str, Any] | None = None,
) -> DataProto:
    """Compute GRPO advantages from each session's final output or per-chunk discounted returns.

    For non-GRPO estimators (such as GAE), delegates to ``compute_advantage()`` unchanged.
    For GRPO:
    - **Chunk-Level mode** (active when ``chunk_id`` and ``chunk_reward`` are present in
      ``data.batch`` with at least one valid non-padding row): groups deduplicated
      ``(uid, session_id, chunk_id)`` returns by ``(uid, chunk_id)``, computes group-relative
      advantages, and broadcasts each chunk's advantage strictly to turns inside that chunk.
    - **Session-Level mode** (default when chunk tensors are absent): only the final output in
      each ``{uid}_{session_id}`` group participates in advantage computation and is broadcast
      across the whole session.

    In both modes, if ``turn_reward_override`` is present in ``data.batch``, turns with finite
    override values receive a bounded negative override advantage relative to their own group
    while normal sibling turns keep their chunk/session advantage.
    """
    if adv_estimator != core_algos.AdvantageEstimator.GRPO:
        return compute_advantage(
            data,
            adv_estimator=adv_estimator,
            gamma=gamma,
            lam=lam,
            num_repeat=num_repeat,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )

    batch_tensor_keys = set(data.batch.keys())
    has_chunk_id = "chunk_id" in batch_tensor_keys
    has_chunk_reward = "chunk_reward" in batch_tensor_keys
    if has_chunk_id != has_chunk_reward:
        raise ValueError(
            "Both 'chunk_id' and 'chunk_reward' must be present together in data.batch; "
            f"got chunk_id={has_chunk_id}, chunk_reward={has_chunk_reward}"
        )
    if has_chunk_id and has_chunk_reward:
        chunk_ids_tensor = data.batch["chunk_id"]
        chunk_rewards_tensor = data.batch["chunk_reward"]
        if chunk_ids_tensor.is_floating_point() or chunk_ids_tensor.dtype == torch.bool:
            raise ValueError(
                f"chunk_id tensor must have an integer dtype (not bool/float), got {chunk_ids_tensor.dtype}"
            )
        if chunk_rewards_tensor.dtype == torch.bool:
            raise ValueError(
                f"chunk_reward tensor must be numeric (not bool), got {chunk_rewards_tensor.dtype}"
            )
        cid_flat = chunk_ids_tensor.reshape(-1)
        rew_flat = (
            chunk_rewards_tensor.reshape(-1)
            if chunk_rewards_tensor.is_floating_point()
            else chunk_rewards_tensor.reshape(-1).to(dtype=torch.float32)
        )
        if int(cid_flat.numel()) != len(batch_keys) or int(rew_flat.numel()) != len(batch_keys):
            raise ValueError(
                f"Chunk tensor length mismatch: batch_keys={len(batch_keys)}, "
                f"chunk_ids={int(cid_flat.numel())}, chunk_rewards={int(rew_flat.numel())}"
            )
        if int(data.batch["response_mask"].shape[0]) != len(batch_keys):
            raise ValueError(
                f"response_mask batch size ({int(data.batch['response_mask'].shape[0])}) "
                f"does not match len(batch_keys) ({len(batch_keys)})"
            )
        real_chunk_mask = cid_flat >= 0
        if bool((real_chunk_mask & ~torch.isfinite(rew_flat)).any().item()):
            raise ValueError(
                "Non-finite chunk_reward (NaN/inf) found on non-padding row (chunk_id >= 0); "
                "refusing to silently drop or fall back"
            )
        if not bool(real_chunk_mask.any().item()):
            # Every row in this batch is synthetic padding (chunk_id < 0): return strict zero advantages.
            zeros = torch.zeros_like(data.batch["response_mask"], dtype=rew_flat.dtype)
            data.batch["advantages"] = zeros
            data.batch["returns"] = zeros
            return data
        if _config_bool(config, "use_kl_in_reward", False):
            raise NotImplementedError(
                "Chunk-wise GRPO does not yet support algorithm.use_kl_in_reward=True"
            )
        norm_adv_by_global_std = _config_bool(config, "norm_adv_by_global_std_in_grpo", False)
        scores, group_tensors, row_group_keys, global_centered_std = _compute_chunk_grpo_advantages(
            batch_keys=batch_keys,
            chunk_ids=chunk_ids_tensor,
            chunk_rewards=rew_flat,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            norm_adv_by_global_std_in_grpo=norm_adv_by_global_std,
            metrics=metrics,
        )
        chunk_adv_clip = _config_optional_positive_float(config, "chunk_adv_clip")
        if chunk_adv_clip is not None:
            valid_mask = torch.tensor(
                [key is not None for key in row_group_keys], device=scores.device, dtype=torch.bool
            )
            valid_count = int(valid_mask.sum().item())
            clipped_mask = valid_mask & (scores.abs() > chunk_adv_clip)
            clipped_count = int(clipped_mask.sum().item())
            scores = torch.clamp(scores, min=-chunk_adv_clip, max=chunk_adv_clip)
            if metrics is not None:
                metrics["adv/chunk_adv_clipped_count"] = float(clipped_count)
                metrics["adv/chunk_adv_clipped_frac"] = (
                    float(clipped_count) / float(valid_count) if valid_count > 0 else 0.0
                )
        if "turn_adv_delta" in batch_tensor_keys:
            scores = _apply_chunk_turn_adv_deltas(
                scores,
                row_group_keys=row_group_keys,
                turn_adv_delta=data.batch["turn_adv_delta"],
                metrics=metrics,
            )
        if "turn_reward_override" in batch_tensor_keys:
            turn_override_adv_floor = _config_nonpositive_float(config, "turn_override_adv_floor", -1.0)
            scores = _apply_chunk_turn_reward_overrides(
                scores,
                group_tensors=group_tensors,
                row_group_keys=row_group_keys,
                turn_reward_override=data.batch["turn_reward_override"],
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                global_centered_std=global_centered_std,
                adv_floor=turn_override_adv_floor,
                metrics=metrics,
            )
        scores = scores.unsqueeze(-1) * data.batch["response_mask"]
        data.batch["advantages"] = scores
        data.batch["returns"] = scores
        return data

    # final session of each agent loop: {uid}_{session_id} => (index, row_index)
    final_sessions: dict[str, tuple[int, int]] = {}
    row_session_keys = []
    for i, key in enumerate(batch_keys):
        fields = key.rsplit("_", 2)
        assert len(fields) == 3, f"Unexpected key format: {key}"
        uid, session_id, index = fields[0], fields[1], int(fields[2])
        session_key = f"{uid}_{session_id}"
        row_session_keys.append(session_key)
        if session_key not in final_sessions or final_sessions[session_key][0] < index:
            final_sessions[session_key] = (index, i)

    # final session indices in batch data
    final_indices = []
    session_key_to_local_index = {}
    for session_key, (_, row_index) in final_sessions.items():
        final_indices.append(row_index)
        session_key_to_local_index[session_key] = len(final_indices) - 1
    row_to_local_index = [session_key_to_local_index[session_key] for session_key in row_session_keys]

    # select final sessions from batch data for group relative advantage computation
    final_data = compute_advantage(
        data.select_idxs(final_indices),
        adv_estimator=adv_estimator,
        gamma=gamma,
        lam=lam,
        num_repeat=num_repeat,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        config=config,
    )
    first_nnz_indices = final_data.batch["response_mask"].argmax(dim=1)
    final_scores = final_data.batch["advantages"][torch.arange(len(final_data)), first_nnz_indices]

    # scatter final scores to all rows in batch data
    scores = final_scores[row_to_local_index]
    if "turn_adv_delta" in data.batch.keys():
        raise NotImplementedError("turn_adv_delta is only supported in chunk-level GRPO mode")
    if "turn_reward_override" in data.batch.keys():
        turn_override_adv_floor = _config_nonpositive_float(config, "turn_override_adv_floor", -1.0)
        scores = _apply_turn_reward_overrides(
            scores,
            final_data=final_data,
            row_to_local_index=row_to_local_index,
            turn_reward_override=data.batch["turn_reward_override"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            adv_floor=turn_override_adv_floor,
            metrics=metrics,
        )
    scores = scores.unsqueeze(-1) * data.batch["response_mask"]

    data.batch["advantages"] = scores
    data.batch["returns"] = scores
    return data
