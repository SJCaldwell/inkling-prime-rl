"""Importance-sampling telemetry and clip-rate diagnostics for multi-turn CISPO/PPO/GSPO."""

from __future__ import annotations

from collections.abc import Sequence
from math import exp
from typing import Any

import tinker


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def extract_training_logprobs(fwd_bwd_result: Any) -> list[list[float]]:
    """Extract per-datum target logprobs from Tinker's ForwardBackwardOutput."""
    return [output["logprobs"].tolist() for output in fwd_bwd_result.loss_fn_outputs]


def compute_is_metrics(
    datums: Sequence[tinker.Datum],
    training_logprobs: Sequence[Sequence[float]],
    *,
    loss_fn: str = "cispo",
    clip_low: float = 0.2,
    clip_high: float = 0.2,
) -> dict[str, float]:
    """Compute Root-assistant-only IS ratio diagnostics across interleaved multi-turn masks."""
    if len(datums) != len(training_logprobs):
        raise ValueError(
            f"datums ({len(datums)}) and training_logprobs ({len(training_logprobs)}) length mismatch"
        )
    if clip_low < 0 or clip_high < 0:
        raise ValueError("clip_low and clip_high must be non-negative")

    low_bound = 1.0 - clip_low
    high_bound = 1.0 + clip_high

    ratios: list[float] = []
    abs_log_diffs: list[float] = []
    clipped_count = 0
    out_of_band_count = 0
    unclipped_neg_spike_count = 0

    for datum, train_lps in zip(datums, training_logprobs, strict=True):
        samp_lps = datum.loss_fn_inputs["logprobs"].tolist()
        advs = datum.loss_fn_inputs["advantages"].tolist()
        mask = datum.loss_fn_inputs["mask"].tolist()

        if not (len(train_lps) == len(samp_lps) == len(advs) == len(mask)):
            raise ValueError("Per-datum logprobs, advantages, and mask must have identical lengths")

        for train_lp, samp_lp, adv, m in zip(train_lps, samp_lps, advs, mask, strict=True):
            if m <= 0.0:
                continue
            log_diff = float(train_lp) - float(samp_lp)
            ratio = exp(min(log_diff, 80.0))
            ratios.append(ratio)
            abs_log_diffs.append(abs(log_diff))

            is_out_of_band = ratio < low_bound or ratio > high_bound
            if is_out_of_band:
                out_of_band_count += 1

            if loss_fn == "cispo":
                if is_out_of_band:
                    clipped_count += 1
            elif loss_fn == "importance_sampling":
                if adv < 0.0 and ratio > high_bound:
                    unclipped_neg_spike_count += 1
            else:
                if (adv > 0.0 and ratio > high_bound) or (adv < 0.0 and ratio < low_bound):
                    clipped_count += 1
                elif adv < 0.0 and ratio > high_bound:
                    unclipped_neg_spike_count += 1

    if not ratios:
        raise ValueError("No unmasked Root assistant tokens found across datums")

    ratios.sort()
    n = len(ratios)
    return {
        "is_ratio/mean": sum(ratios) / n,
        "is_ratio/p95": _quantile(ratios, 0.95),
        "is_ratio/p99": _quantile(ratios, 0.99),
        "is_ratio/max": ratios[-1],
        "is_ratio/clip_frac": clipped_count / n,
        "is_ratio/out_of_band_frac": out_of_band_count / n,
        "is_ratio/unclipped_neg_spike_frac": unclipped_neg_spike_count / n,
        "is_ratio/abs_log_diff_mean": sum(abs_log_diffs) / n,
    }
