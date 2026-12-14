"""Group-relative Dr. GRPO advantage computation for multi-turn, multi-segment episodes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Literal

LengthNorm = Literal["token", "sequence", "constant"]


@dataclass(frozen=True)
class AdvantageBatch:
    """Per-group advantages alongside batch-level reward and efficiency metrics."""

    advantages: list[list[float]]
    informative_mask: list[bool]
    metrics: dict[str, float]


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    normalize_by_std: bool = False,
    eps: float = 1e-8,
) -> list[float]:
    """Compute centered (Dr. GRPO default: `normalize_by_std=False`) group advantages."""
    if not rewards:
        raise ValueError("reward group must be non-empty")
    if eps < 0:
        raise ValueError("eps must be non-negative")

    n = len(rewards)
    mean = sum(rewards) / n
    centered = [float(r) - mean for r in rewards]

    if all(diff == 0.0 for diff in centered):
        return [0.0] * n
    if not normalize_by_std:
        return centered

    std = sqrt(sum(diff * diff for diff in centered) / n)
    denom = std + eps
    return [diff / denom for diff in centered]


def compute_batch_advantages(
    reward_groups: Sequence[Sequence[float]],
    *,
    normalize_by_std: bool = False,
    eps: float = 1e-8,
) -> AdvantageBatch:
    """Compute group advantages and effective-batch-efficiency telemetry across task groups."""
    if not reward_groups:
        raise ValueError("reward_groups must be non-empty")

    advantages: list[list[float]] = []
    informative_mask: list[bool] = []
    all_rewards: list[float] = []
    all_zero_groups = 0
    all_one_groups = 0

    for group in reward_groups:
        group_advs = compute_group_advantages(
            group, normalize_by_std=normalize_by_std, eps=eps
        )
        advantages.append(group_advs)
        all_rewards.extend(float(r) for r in group)

        is_all_zero = all(r == 0.0 for r in group)
        is_all_one = all(r == 1.0 for r in group)
        all_zero_groups += int(is_all_zero)
        all_one_groups += int(is_all_one)
        informative_mask.append(any(a != 0.0 for a in group_advs))

    num_groups = len(reward_groups)
    num_informative = sum(informative_mask)
    reward_mean = sum(all_rewards) / len(all_rewards)
    reward_var = sum((r - reward_mean) ** 2 for r in all_rewards) / len(all_rewards)

    metrics = {
        "reward/mean": reward_mean,
        "reward/std": sqrt(reward_var),
        "batch/frac_all_zero_groups": all_zero_groups / num_groups,
        "batch/frac_all_one_groups": all_one_groups / num_groups,
        "batch/frac_informative_groups": num_informative / num_groups,
    }
    return AdvantageBatch(
        advantages=advantages,
        informative_mask=informative_mask,
        metrics=metrics,
    )


def scale_advantages_for_length(
    advantages: Sequence[float],
    episode_assistant_lengths: Sequence[int],
    *,
    mode: LengthNorm = "constant",
    max_tokens: int | None = None,
) -> list[float]:
    """Rescale per-episode advantages for Dr. GRPO (`constant`), GRPO (`sequence`), or DAPO (`token`).

    Applied at the **episode level** (summing trainable Root assistant tokens across all
    pre-fold and post-fold segments) so context-folded episodes are never double-weighted.
    """
    if len(advantages) != len(episode_assistant_lengths):
        raise ValueError("advantages and episode_assistant_lengths must have identical lengths")
    if not advantages:
        return []
    if any(length <= 0 for length in episode_assistant_lengths):
        raise ValueError("all episode assistant lengths must be positive")

    mean_len = sum(episode_assistant_lengths) / len(episode_assistant_lengths)
    if mode == "token":
        return [float(a) for a in advantages]
    if mode == "sequence":
        return [
            float(a) * (mean_len / length)
            for a, length in zip(advantages, episode_assistant_lengths, strict=True)
        ]
    if mode == "constant":
        if max_tokens is None or max_tokens <= 0:
            raise ValueError("max_tokens must be positive for constant (Dr. GRPO) length norm")
        scale = mean_len / max_tokens
        return [float(a) * scale for a in advantages]
    raise ValueError(f"Unknown length_norm mode: {mode!r}")
