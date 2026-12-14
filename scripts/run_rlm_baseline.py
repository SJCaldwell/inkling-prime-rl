"""Step-0 Calibration Eval for the 4 semantic RLM task families in `/Users/shane/dev/rlm-tasks`.

Measures Goldilocks difficulty (exact pass@1 / pass@4 AND mean F1) plus genuine RLM
elicitation (`sub_calls_per_ep`, `parallel_batch_width`, `context_folds_per_ep`,
`root_context_peak_tokens`, `tool_error_rate`) on `thinkingmachines/Inkling-2-Mini`
before generating the full training pool.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import tinker
import wandb

from inkling_prime_rl.budget import INKLING2_MINI_256K_PRICING, BudgetTracker
from inkling_prime_rl.rollout import (
    EpisodeMetrics,
    EpisodeResult,
    RolloutConfig,
    TaskSpec,
    TinkerSamplingBackend,
    run_episode,
)
from inkling_prime_rl.sandbox_pool import ModalSandboxPool, ModalSandboxPoolConfig
from inkling_prime_rl.tasks.rlm_hub_adapter import load_rlm_hub_dev_tasks
from inkling_prime_rl.telemetry import (
    FlightInstrumentsV2,
    compute_agentic_metrics,
    compute_eval_pass_metrics,
)


def _load_env_keys() -> None:
    for env_path in (
        Path("/Users/shane/dev/inkling-prime-rl/.env"),
        Path("/Users/shane/dev/rlvr-single-turn-lab/.env"),
    ):
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in ("TINKER_API_KEY", "WANDB_API_KEY") and k not in os.environ and v:
                os.environ[k] = v


def _parse_f1(detail: str) -> float:
    m = re.search(r"f1=([0-9.]+)", detail)
    return float(m.group(1)) if m else 0.0


async def _run_one(
    task: TaskSpec,
    *,
    sample_idx: int,
    policy: TinkerSamplingBackend,
    sandbox_pool: ModalSandboxPool,
    cfg: RolloutConfig,
    sem: asyncio.Semaphore,
    timeout_s: float,
) -> EpisodeResult:
    async with sem:
        t0 = time.monotonic()
        try:
            ep = await asyncio.wait_for(
                run_episode(
                    task,
                    policy=policy,
                    sandbox_pool=sandbox_pool,
                    config=cfg,
                    policy_version=0,
                ),
                timeout=timeout_s,
            )
            f1 = _parse_f1(ep.verifier_detail)
            print(
                f"  [done] {task.pool_name:28s} {task.task_id[:36]:36s} #{sample_idx} "
                f"pass={int(ep.passed)} f1={f1:.2f} turns={ep.metrics.turns} "
                f"errs={ep.metrics.tool_errors} subs={ep.metrics.sub_calls} "
                f"max_w={max(ep.metrics.parallel_batch_widths, default=0)} "
                f"folds={ep.metrics.context_folds} peak={ep.metrics.root_context_peak_tokens} "
                f"t={ep.metrics.duration_seconds:.1f}s",
                flush=True,
            )
            return ep
        except Exception as exc:
            dur = time.monotonic() - t0
            print(
                f"  [ERR ] {task.pool_name:28s} {task.task_id[:36]:36s} #{sample_idx} "
                f"{type(exc).__name__}: {str(exc)[:140]} ({dur:.1f}s)",
                flush=True,
            )
            return EpisodeResult(
                task_id=task.task_id,
                segments=[],
                final_answer="",
                reward=0.0,
                raw_reward=0.0,
                passed=False,
                verifier_detail=f"episode_error: {type(exc).__name__}: {exc}",
                metrics=EpisodeMetrics(duration_seconds=dur, tool_errors=1, tool_calls=1),
                pool_name=task.pool_name,
            )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step-0 RLM Tasks Calibration Eval")
    parser.add_argument("--count-per-family", type=int, default=3)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--max-tokens-per-turn", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--episode-timeout", type=float, default=600.0)
    parser.add_argument("--wandb-project", type=str, default="Inkling-2-Mini-prime-adapted")
    parser.add_argument("--run-name", type=str, default="step0-rlm-tasks-baseline")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    _load_env_keys()
    run_dir = Path("artifacts/runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_rlm_hub_dev_tasks(count_per_family=args.count_per_family)
    print(
        f"Loaded {len(tasks)} RLM Dev tasks x {args.samples} samples = "
        f"{len(tasks) * args.samples} episodes.",
        flush=True,
    )

    sc = tinker.ServiceClient()
    sampling_client = await sc.create_sampling_client(
        base_model="thinkingmachines/Inkling-2-Mini"
    )
    policy = TinkerSamplingBackend(
        sampling_client, model_name="thinkingmachines/Inkling-2-Mini"
    )

    rollout_cfg = RolloutConfig(
        max_turns=args.max_turns,
        max_tokens_per_turn=args.max_tokens_per_turn,
        temperature=args.temperature,
        inline_cap_chars=20_000,
        max_sub_calls_per_episode=32,
        subagent_max_turns=6,
        subagent_max_tokens_per_turn=4096,
        auto_fold_threshold_tokens=106_000,
        max_folds_per_episode=4,
        apply_reward_shaping=True,
    )

    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="eval-rlm-calibration",
            config={
                "base_model": "thinkingmachines/Inkling-2-Mini:peft:262144",
                "step": 0,
                "num_rlm_tasks": len(tasks),
                "samples_per_task": args.samples,
                "max_turns": args.max_turns,
                "max_sub_calls_per_episode": 32,
                "auto_fold_threshold_tokens": 106_000,
            },
        )

    instruments = FlightInstrumentsV2(run_dir, wandb_run=wandb_run)
    budget = BudgetTracker(max_dollars=25.0, pricing=INKLING2_MINI_256K_PRICING)

    sandbox_pool = ModalSandboxPool(
        ModalSandboxPoolConfig(
            pool_size=min(8, args.concurrency),
            cpu=2.0,
            memory_mb=2048,
            sandbox_timeout_s=900,
            idle_timeout_s=300,
            block_network=True,
        )
    )
    await sandbox_pool.start()
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.monotonic()
    try:
        coros = [
            _run_one(
                task,
                sample_idx=s,
                policy=policy,
                sandbox_pool=sandbox_pool,
                cfg=rollout_cfg,
                sem=sem,
                timeout_s=args.episode_timeout,
            )
            for task in tasks
            for s in range(args.samples)
        ]
        flat = list(await asyncio.gather(*coros))
    finally:
        await sandbox_pool.close()

    wall_s = time.monotonic() - t0
    grouped: list[list[EpisodeResult]] = []
    idx = 0
    for _ in tasks:
        grouped.append(flat[idx : idx + args.samples])
        idx += args.samples

    for ep in flat:
        budget.record_eval(
            prompt_tokens=ep.metrics.uncached_prefill_tokens,
            cached_prompt_tokens=ep.metrics.cached_prefill_tokens,
            completion_tokens=(
                ep.metrics.total_root_assistant_tokens + ep.metrics.total_subagent_sample_tokens
            ),
        )

    ks = [k for k in (1, 4) if args.samples >= k]
    pass_metrics = compute_eval_pass_metrics([[e.passed for e in g] for g in grouped], ks=ks)
    agent_metrics = compute_agentic_metrics(flat)

    by_family: dict[str, list[list[EpisodeResult]]] = {}
    for task, grp in zip(tasks, grouped, strict=True):
        fam = str(task.metadata.get("family", task.pool_name))
        by_family.setdefault(fam, []).append(grp)

    fam_metrics: dict[str, float] = {}
    for fam, fgroups in by_family.items():
        pm = compute_eval_pass_metrics([[e.passed for e in g] for g in fgroups], ks=ks)
        fflat = [e for g in fgroups for e in g]
        fa = compute_agentic_metrics(fflat)
        f1s = [_parse_f1(e.verifier_detail) for e in fflat]
        for mk, mv in pm.items():
            fam_metrics[f"eval/rlm/{fam}/{mk.replace('eval/', '')}"] = mv
        fam_metrics[f"eval/rlm/{fam}/f1_mean"] = sum(f1s) / len(f1s)
        fam_metrics[f"eval/rlm/{fam}/sub_calls_per_ep"] = fa["agent/sub_calls_per_ep"]
        fam_metrics[f"eval/rlm/{fam}/parallel_batch_width"] = fa["agent/parallel_batch_width"]
        fam_metrics[f"eval/rlm/{fam}/context_folds_per_ep"] = fa["agent/context_folds_per_ep"]
        fam_metrics[f"eval/rlm/{fam}/tool_error_rate"] = fa["agent/tool_error_rate"]
        fam_metrics[f"eval/rlm/{fam}/turns_p50"] = fa["agent/turns_p50"]
        fam_metrics[f"eval/rlm/{fam}/root_context_peak_tokens"] = fa["agent/root_context_peak_tokens"]

    all_f1s = [_parse_f1(e.verifier_detail) for e in flat]
    summary: dict[str, float | int] = {
        **pass_metrics,
        "eval/f1_mean": sum(all_f1s) / len(all_f1s),
        **fam_metrics,
        **{f"eval/{k}": v for k, v in agent_metrics.items()},
        "eval/wall_seconds": wall_s,
        "eval/cost_usd": budget.total_cost_usd,
        "eval/uncached_prefill_tokens": budget.eval_prefill_tokens,
        "eval/cached_prefill_tokens": budget.eval_cached_prefill_tokens,
        "eval/sample_tokens": budget.eval_sample_tokens,
    }
    instruments.log_eval_metrics(0, summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "task_id": e.task_id,
                    "pool": e.pool_name,
                    "passed": e.passed,
                    "f1": _parse_f1(e.verifier_detail),
                    "turns": e.metrics.turns,
                    "tool_calls": e.metrics.tool_calls,
                    "tool_errors": e.metrics.tool_errors,
                    "sub_calls": e.metrics.sub_calls,
                    "parallel_batch_widths": e.metrics.parallel_batch_widths,
                    "context_folds": e.metrics.context_folds,
                    "root_context_peak_tokens": e.metrics.root_context_peak_tokens,
                    "stdout_dumps": e.metrics.stdout_dumps,
                    "duration_seconds": round(e.metrics.duration_seconds, 2),
                    "verifier_detail": e.verifier_detail[:280],
                }
            )
            for e in flat
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n================ STEP-0 RLM CALIBRATION SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    asyncio.run(main())
