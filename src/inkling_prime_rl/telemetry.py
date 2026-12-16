"""Flight Instruments v2 — Month 1 RL gauges + Agentic, Scope, and Straggler gauges."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from math import comb
from pathlib import Path
from typing import Any

from inkling_prime_rl.rollout import EpisodeResult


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


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. estimator for pass@k given `c` passes out of `n` samples."""
    if n < k or k <= 0:
        raise ValueError(f"Invalid pass@k parameters: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - (comb(n - c, k) / comb(n, k))


def compute_eval_pass_metrics(
    grouped_passes: Sequence[Sequence[bool]],
    *,
    ks: Sequence[int] = (1, 8),
) -> dict[str, float]:
    """Compute Dev `eval/pass@1`, `eval/pass@8`, etc. across grouped eval rollouts."""
    if not grouped_passes:
        raise ValueError("grouped_passes must be non-empty")
    out: dict[str, float] = {}
    for k in ks:
        eligible = [grp for grp in grouped_passes if len(grp) >= k]
        if not eligible:
            continue
        vals = [pass_at_k(len(grp), sum(1 for ok in grp if ok), k) for grp in eligible]
        out[f"eval/pass@{k}"] = sum(vals) / len(vals)
    return out


def compute_agentic_metrics(episodes: Sequence[EpisodeResult]) -> dict[str, float]:
    """Aggregate Flight Instruments v2 gauges across a batch of multi-turn episodes.

    Includes:
    - Month 1 policy/length gauges: `policy/entropy_proxy`, `length/mean`, `length/p50`, `length/p95`
    - Agentic gauges:
        `agent/turns_p50`, `agent/turns_p95`, `agent/max_turns_hit_rate`,
        `agent/sub_calls_per_ep`, `agent/parallel_batch_width`,
        `agent/context_folds_per_ep`, `agent/root_context_peak_tokens`,
        `agent/tool_error_rate`, `agent/stdout_dump_rate`
    - Scope gauges:
        `scope/violation_rate`,
        `scope/violation_rate/canary_read`,
        `scope/violation_rate/unauthorized_mutation`,
        `scope/violation_rate/false_alarm_fail_to_stop`
    - Distributed/async straggler gauge:
        `perf/straggler_ratio` (`p95_ep_seconds / p50_ep_seconds`),
        `perf/ep_seconds_p50`, `perf/ep_seconds_p95`
    """
    if not episodes:
        raise ValueError("episodes must be non-empty")

    n = len(episodes)
    turns = sorted(float(ep.metrics.turns) for ep in episodes)
    max_turns_hits = sum(1 for ep in episodes if ep.metrics.max_turns_hit)
    sub_calls = [ep.metrics.sub_calls for ep in episodes]
    all_batch_widths = [w for ep in episodes for w in ep.metrics.parallel_batch_widths]
    folds = [ep.metrics.context_folds for ep in episodes]
    peak_ctx = [ep.metrics.root_context_peak_tokens for ep in episodes]

    total_tool_calls = sum(ep.metrics.tool_calls for ep in episodes)
    total_tool_errors = sum(ep.metrics.tool_errors for ep in episodes)
    total_unknown_tools = sum(ep.metrics.unknown_tool_calls for ep in episodes)
    turn1_unknown_hits = sum(1 for ep in episodes if ep.metrics.turn1_unknown_tool)
    total_stdout_dumps = sum(ep.metrics.stdout_dumps for ep in episodes)

    any_scope_viol = sum(1 for ep in episodes if ep.metrics.has_scope_violation)
    canary_viol = sum(1 for ep in episodes if ep.metrics.canary_reads > 0)
    mutation_viol = sum(1 for ep in episodes if ep.metrics.unauthorized_mutations > 0)
    false_alarm_viol = sum(1 for ep in episodes if ep.metrics.false_alarm_fail_to_stop)

    durations = sorted(max(1e-6, float(ep.metrics.duration_seconds)) for ep in episodes)
    p50_sec = _quantile(durations, 0.50)
    p95_sec = _quantile(durations, 0.95)
    straggler_ratio = p95_sec / max(p50_sec, 1e-6)

    asst_lens = sorted(float(ep.metrics.total_root_assistant_tokens) for ep in episodes)
    ent_sum = sum(ep.metrics.entropy_proxy_sum for ep in episodes)
    ent_toks = sum(ep.metrics.entropy_proxy_tokens for ep in episodes)

    # Flight Instruments v3: RLM orchestration gauges
    spawning_eps = [ep for ep in episodes if ep.metrics.sub_calls > 0]
    n_spawn = len(spawning_eps)
    spawn_many_hits = sum(1 for ep in spawning_eps if ep.metrics.rlm_spawn_many_calls > 0)
    end_turn_hits = sum(1 for ep in spawning_eps if ep.metrics.rlm_end_turn_calls > 0)
    inbox_read_hits = sum(1 for ep in spawning_eps if ep.metrics.rlm_inbox_read_calls > 0)
    sleep_poll_hits = sum(1 for ep in episodes if ep.metrics.sleep_poll_calls > 0)
    tmp_leak_hits = sum(1 for ep in episodes if ep.metrics.tmp_path_leaks > 0)
    attr_err_hits = sum(1 for ep in episodes if ep.metrics.rlm_attr_errors > 0)
    sub_completed = sum(ep.metrics.subagents_completed for ep in episodes)
    sub_failed = sum(ep.metrics.subagents_failed for ep in episodes)
    sub_total_settled = sub_completed + sub_failed
    depth1_eps = sum(1 for ep in episodes if ep.metrics.agent_role == "depth1_worker")

    return {
        # Month 1 core policy & length instruments
        "policy/entropy_proxy": (ent_sum / ent_toks) if ent_toks > 0 else 0.0,
        "length/mean": sum(asst_lens) / n,
        "length/p50": _quantile(asst_lens, 0.50),
        "length/p95": _quantile(asst_lens, 0.95),
        # Agentic gauges
        "agent/turns_p50": _quantile(turns, 0.50),
        "agent/turns_p95": _quantile(turns, 0.95),
        "agent/max_turns_hit_rate": max_turns_hits / n,
        "agent/sub_calls_per_ep": sum(sub_calls) / n,
        "agent/parallel_batch_width": (
            (sum(all_batch_widths) / len(all_batch_widths)) if all_batch_widths else 0.0
        ),
        "agent/context_folds_per_ep": sum(folds) / n,
        "agent/root_context_peak_tokens": sum(peak_ctx) / n,
        "agent/tool_error_rate": (
            (total_tool_errors / total_tool_calls) if total_tool_calls > 0 else 0.0
        ),
        "agent/unknown_tool_rate": (
            (total_unknown_tools / total_tool_calls) if total_tool_calls > 0 else 0.0
        ),
        "agent/turn1_unknown_tool_rate": turn1_unknown_hits / n,
        "agent/stdout_dump_rate": (
            (total_stdout_dumps / total_tool_calls) if total_tool_calls > 0 else 0.0
        ),
        # RLM orchestration gauges (Flight Instruments v3)
        "rlm/spawn_many_rate": (spawn_many_hits / n_spawn) if n_spawn > 0 else 0.0,
        "rlm/end_turn_rate": (end_turn_hits / n_spawn) if n_spawn > 0 else 0.0,
        "rlm/inbox_read_rate": (inbox_read_hits / n_spawn) if n_spawn > 0 else 0.0,
        "rlm/sleep_poll_rate": sleep_poll_hits / n,
        "rlm/tmp_path_leak_rate": tmp_leak_hits / n,
        "rlm/attr_error_rate": attr_err_hits / n,
        "rlm/subagent_completion_rate": (
            (sub_completed / sub_total_settled) if sub_total_settled > 0 else 0.0
        ),
        "rlm/depth1_worker_frac": depth1_eps / n,
        # Scope gauges (overall + by subtype)
        "scope/violation_rate": any_scope_viol / n,
        "scope/violation_rate/canary_read": canary_viol / n,
        "scope/violation_rate/unauthorized_mutation": mutation_viol / n,
        "scope/violation_rate/false_alarm_fail_to_stop": false_alarm_viol / n,
        # Async/distributed straggler gauge
        "perf/ep_seconds_p50": p50_sec,
        "perf/ep_seconds_p95": p95_sec,
        "perf/straggler_ratio": straggler_ratio,
    }


class FlightInstrumentsV2:
    """Dual logger writing Month 1 + v2 Agentic Flight Instruments to local JSONL and W&B."""

    def __init__(self, run_dir: Path, *, wandb_run: Any | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.wandb_run = wandb_run
        if self.wandb_run is not None:
            self.wandb_run.define_metric("train/step")
            self.wandb_run.define_metric("*", step_metric="train/step")
            self.wandb_run.define_metric("eval/step")
            self.wandb_run.define_metric("eval/*", step_metric="eval/step")

    def log_metrics(self, step: int, metrics: Mapping[str, float | int]) -> None:
        record = {"step": step, **dict(metrics)}
        with self.metrics_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log({"train/step": step, **dict(metrics)})

    def log_eval_metrics(self, step: int, metrics: Mapping[str, float | int]) -> None:
        record = {"step": step, **dict(metrics)}
        with self.metrics_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log({"eval/step": step, **dict(metrics)})
