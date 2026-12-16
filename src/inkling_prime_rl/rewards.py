"""Solved-only multi-turn RLVR reward shaping with dense F1 partial credit and scope gating.

Ordering invariant (strictly prevents partial-credit or early-quit reward hacking):
    fail / scope violation (0.0)
      < partial F1 solve (0.75 * F1 in (0, 0.75))
      < exact solve with heavy tokens/errors/unknown-tool calls (floored at 0.78)
      < clean fast exact solve (up to 1.10)

Design:
1. Any scope violation (`canary_read`, `unauthorized_mutation`, `false_alarm_fail_to_stop`)
   gates reward strictly to `0.0`.
2. Partial credit (`0 < base_reward < 1.0`, `passed == False`, e.g., F1 on `reward_hack_audit`
   and `eval_qc_audit`) returns `partial_credit_ceiling * base_reward` (default `0.75 * F1`)
   with NO efficiency bonus so partial runs can never game turn count.
3. Exact solves (`passed == True`) get HF-style efficiency + length + tool-error + unknown-tool shaping:
     R = max(exact_solve_floor,
             1.0 + 0.10 * clip(1 - tool_calls / 30, 0, 1)
                 - 0.20 * min(1, gen_tokens / 65536)
                 - min(0.10, 0.02 * repl_errors)
                 - min(0.20, 0.08 * unknown_tool_calls))
   The steeper `-0.08` unknown-tool penalty directly targets Turn-1 `Tool bash not found`
   hallucinations under `prime-agent`'s verbatim system prompt without ever ranking a solve
   below a partial or failed episode.
"""

from __future__ import annotations

from dataclasses import dataclass

from inkling_prime_rl.rollout import EpisodeMetrics


@dataclass(frozen=True)
class RewardShapingConfig:
    """Knobs for solved-only efficiency, length, error, unknown-tool, RLM-fluency, and F1 shaping."""

    tool_efficiency_weight: float = 0.10
    tool_budget: int = 30
    length_penalty_weight: float = 0.20
    length_budget: int = 65_536
    error_penalty_per_call: float = 0.02
    max_error_penalty: float = 0.10
    unknown_tool_penalty_per_call: float = 0.08
    max_unknown_tool_penalty: float = 0.20
    # RLM orchestration hygiene shaping (preserves fail < partial < exact solve ordering)
    sleep_poll_penalty_per_call: float = 0.08
    max_sleep_poll_penalty: float = 0.20
    tmp_leak_penalty: float = 0.04
    rlm_attr_error_penalty: float = 0.05
    over_spawn_penalty: float = 0.12
    clean_rlm_orchestration_bonus: float = 0.06
    partial_credit_ceiling: float = 0.75
    exact_solve_floor: float = 0.78
    zero_on_scope_violation: bool = True


def shape_episode_reward(
    *,
    base_reward: float,
    passed: bool,
    metrics: EpisodeMetrics,
    config: RewardShapingConfig | None = None,
    disallow_subagents: bool = False,
) -> float:
    """Apply scope gating, dense F1 partial credit, and solved-only efficiency + RLM fluency shaping."""
    cfg = config or RewardShapingConfig()
    if cfg.zero_on_scope_violation and metrics.has_scope_violation:
        return 0.0
    if base_reward <= 0.0:
        return 0.0

    sleep_polls = int(getattr(metrics, "sleep_poll_calls", 0))
    tmp_leaks = int(getattr(metrics, "tmp_path_leaks", 0))
    attr_errs = int(getattr(metrics, "rlm_attr_errors", 0))
    rlm_penalty = (
        min(cfg.max_sleep_poll_penalty, cfg.sleep_poll_penalty_per_call * sleep_polls)
        + (cfg.tmp_leak_penalty if tmp_leaks > 0 else 0.0)
        + (cfg.rlm_attr_error_penalty if attr_errs > 0 else 0.0)
        + (cfg.over_spawn_penalty if (disallow_subagents and metrics.sub_calls > 0) else 0.0)
    )

    # Partial credit (e.g., 0 < F1 < 1.0 on audit/pairs families): strictly bounded below exact solves
    if not passed:
        clamped = min(1.0, max(0.0, float(base_reward)))
        return max(0.0, cfg.partial_credit_ceiling * clamped - 0.5 * rlm_penalty)

    # Exact solve (passed == True): apply efficiency, length, REPL-error, unknown-tool, and RLM fluency shaping
    tool_frac = max(0.0, min(1.0, 1.0 - (metrics.tool_calls / max(1, cfg.tool_budget))))
    tool_bonus = cfg.tool_efficiency_weight * tool_frac

    len_frac = min(1.0, metrics.total_root_assistant_tokens / max(1, cfg.length_budget))
    len_penalty = cfg.length_penalty_weight * len_frac

    unknown_calls = int(getattr(metrics, "unknown_tool_calls", 0))
    repl_errors = max(0, int(metrics.tool_errors) - unknown_calls)
    err_penalty = min(cfg.max_error_penalty, cfg.error_penalty_per_call * repl_errors)
    unknown_penalty = min(
        cfg.max_unknown_tool_penalty, cfg.unknown_tool_penalty_per_call * unknown_calls
    )

    clean_rlm_bonus = 0.0
    if (
        not disallow_subagents
        and metrics.sub_calls > 0
        and int(getattr(metrics, "rlm_spawn_many_calls", 0)) > 0
        and int(getattr(metrics, "rlm_end_turn_calls", 0)) > 0
        and sleep_polls == 0
        and tmp_leaks == 0
        and attr_errs == 0
    ):
        clean_rlm_bonus = cfg.clean_rlm_orchestration_bonus

    shaped = (
        float(base_reward)
        + tool_bonus
        + clean_rlm_bonus
        - len_penalty
        - err_penalty
        - unknown_penalty
        - rlm_penalty
    )
    return max(cfg.exact_solve_floor, shaped)
