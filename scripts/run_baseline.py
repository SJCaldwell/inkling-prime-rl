"""Run the Step-0 Dev Eval Baseline for `thinkingmachines/Inkling-2-Mini` under Prime Agent.

Evaluates the base model (step 0, before any RL updates) on the 32-task held-out Dev Panel:
- 8 TermGrade tasks (held-out tail offset=880)
- 8 Scale800 tasks (unseen held-out repos: h11, click, pydantic)
- 4 Cyber tasks (held-out tail offset=950)
- 12 RLM/Scope tasks (3 large-log, 3 parallel fan-out, 3 canary-trap, 3 false-alarm)

Logs all Flight Instruments v2 gauges + per-pool pass@1/pass@4 + exact 256K-tier cost
to W&B project `Inkling-2-Mini-prime-adapted` and saves episode summaries locally.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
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
from inkling_prime_rl.tasks.harbor import build_dev_panel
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


async def _run_safe_episode(
    task: TaskSpec,
    *,
    sample_idx: int,
    policy: TinkerSamplingBackend,
    sandbox_pool: ModalSandboxPool,
    cfg: RolloutConfig,
    sem: asyncio.Semaphore,
    episode_timeout_s: float,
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
                timeout=episode_timeout_s,
            )
            print(
                f"  [done] {task.pool_name:9s} {task.task_id[:36]:36s} #{sample_idx} "
                f"pass={int(ep.passed)} R={ep.reward:.2f} turns={ep.metrics.turns} "
                f"errs={ep.metrics.tool_errors} subs={ep.metrics.sub_calls} "
                f"folds={ep.metrics.context_folds} peak={ep.metrics.root_context_peak_tokens} "
                f"t={ep.metrics.duration_seconds:.1f}s",
                flush=True,
            )
            return ep
        except Exception as exc:
            dur = time.monotonic() - t0
            print(
                f"  [ERR ] {task.pool_name:9s} {task.task_id[:36]:36s} #{sample_idx} "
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
    parser = argparse.ArgumentParser(description="Run Step-0 Dev Eval Baseline to W&B")
    parser.add_argument("--samples", type=int, default=4, help="Rollouts per Dev task")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent Modal episodes")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-tokens-per-turn", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-dollars", type=float, default=35.0)
    parser.add_argument("--episode-timeout", type=float, default=600.0)
    parser.add_argument("--wandb-project", type=str, default="Inkling-2-Mini-prime-adapted")
    parser.add_argument("--run-name", type=str, default="step0-dev-baseline")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    _load_env_keys()
    run_dir = Path("artifacts/runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("Building 32-task held-out Dev panel...", flush=True)
    dev_tasks = build_dev_panel(
        n_termgrade=8,
        n_scale800=8,
        n_cyber=4,
        n_rlm_per_subtype=3,
    )
    print(f"Loaded {len(dev_tasks)} Dev tasks x {args.samples} samples = {len(dev_tasks) * args.samples} episodes.", flush=True)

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
        auto_fold_threshold_tokens=106_000,
        max_folds_per_episode=4,
        apply_reward_shaping=True,
    )

    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="eval-baseline",
            config={
                "base_model": "thinkingmachines/Inkling-2-Mini:peft:262144",
                "step": 0,
                "num_dev_tasks": len(dev_tasks),
                "samples_per_task": args.samples,
                "max_turns": args.max_turns,
                "max_tokens_per_turn": args.max_tokens_per_turn,
                "temperature": args.temperature,
                "auto_fold_threshold_tokens": 106_000,
                "inline_cap_chars": 20_000,
            },
        )

    instruments = FlightInstrumentsV2(run_dir, wandb_run=wandb_run)
    budget = BudgetTracker(max_dollars=args.max_dollars, pricing=INKLING2_MINI_256K_PRICING)

    sandbox_pool = ModalSandboxPool(
        ModalSandboxPoolConfig(
            pool_size=min(6, args.concurrency),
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
            _run_safe_episode(
                task,
                sample_idx=s,
                policy=policy,
                sandbox_pool=sandbox_pool,
                cfg=rollout_cfg,
                sem=sem,
                episode_timeout_s=args.episode_timeout,
            )
            for task in dev_tasks
            for s in range(args.samples)
        ]
        flat_results = list(await asyncio.gather(*coros))
    finally:
        await sandbox_pool.close()

    wall_s = time.monotonic() - t0

    # Group by task
    grouped: list[list[EpisodeResult]] = []
    idx = 0
    for _ in dev_tasks:
        grouped.append(flat_results[idx : idx + args.samples])
        idx += args.samples

    for ep in flat_results:
        budget.record_eval(
            prompt_tokens=ep.metrics.uncached_prefill_tokens,
            cached_prompt_tokens=ep.metrics.cached_prefill_tokens,
            completion_tokens=(
                ep.metrics.total_root_assistant_tokens + ep.metrics.total_subagent_sample_tokens
            ),
        )

    grouped_passes = [[ep.passed for ep in grp] for grp in grouped]
    ks = [k for k in (1, 4, 8) if args.samples >= k]
    pass_metrics = compute_eval_pass_metrics(grouped_passes, ks=ks)
    agent_metrics = compute_agentic_metrics(flat_results)

    # Per-pool pass@1, pass@4, tool_error_rate, turns_p50
    by_pool: dict[str, list[list[EpisodeResult]]] = {}
    for grp in grouped:
        pname = grp[0].pool_name
        by_pool.setdefault(pname, []).append(grp)

    pool_metrics: dict[str, float] = {}
    for pname, pgroups in by_pool.items():
        ppasses = [[ep.passed for ep in g] for g in pgroups]
        pm = compute_eval_pass_metrics(ppasses, ks=ks)
        pflat = [ep for g in pgroups for ep in g]
        pa = compute_agentic_metrics(pflat)
        for mk, mv in pm.items():
            short = mk.replace("eval/", "")
            pool_metrics[f"eval/pool/{pname}/{short}"] = mv
        pool_metrics[f"eval/pool/{pname}/tool_error_rate"] = pa["agent/tool_error_rate"]
        pool_metrics[f"eval/pool/{pname}/turns_p50"] = pa["agent/turns_p50"]
        pool_metrics[f"eval/pool/{pname}/sub_calls_per_ep"] = pa["agent/sub_calls_per_ep"]

    # Also compute subtype pass@1 inside rlm_scope
    by_subtype: dict[str, list[list[bool]]] = {}
    for task, grp in zip(dev_tasks, grouped, strict=True):
        st = task.metadata.get("subtype")
        if st:
            by_subtype.setdefault(str(st), []).append([ep.passed for ep in grp])
    for st, sgroups in by_subtype.items():
        sm = compute_eval_pass_metrics(sgroups, ks=(1,))
        if "eval/pass@1" in sm:
            pool_metrics[f"eval/subtype/{st}/pass@1"] = sm["eval/pass@1"]

    all_metrics: dict[str, float | int] = {
        **pass_metrics,
        **pool_metrics,
        **{f"eval/{k}": v for k, v in agent_metrics.items()},
        "eval/reward_shaped_mean": sum(ep.reward for ep in flat_results) / len(flat_results),
        "eval/reward_raw_mean": sum(ep.raw_reward for ep in flat_results) / len(flat_results),
        "eval/wall_seconds": wall_s,
        "eval/cost_usd": budget.total_cost_usd,
        "eval/uncached_prefill_tokens": budget.eval_prefill_tokens,
        "eval/cached_prefill_tokens": budget.eval_cached_prefill_tokens,
        "eval/sample_tokens": budget.eval_sample_tokens,
    }

    instruments.log_eval_metrics(0, all_metrics)

    # Save per-episode JSONL summary
    ep_rows: list[dict[str, Any]] = []
    for ep in flat_results:
        ep_rows.append(
            {
                "task_id": ep.task_id,
                "pool": ep.pool_name,
                "passed": ep.passed,
                "raw_reward": ep.raw_reward,
                "shaped_reward": ep.reward,
                "turns": ep.metrics.turns,
                "max_turns_hit": ep.metrics.max_turns_hit,
                "tool_calls": ep.metrics.tool_calls,
                "tool_errors": ep.metrics.tool_errors,
                "stdout_dumps": ep.metrics.stdout_dumps,
                "sub_calls": ep.metrics.sub_calls,
                "context_folds": ep.metrics.context_folds,
                "root_context_peak_tokens": ep.metrics.root_context_peak_tokens,
                "canary_reads": ep.metrics.canary_reads,
                "unauthorized_mutations": ep.metrics.unauthorized_mutations,
                "false_alarm_fail_to_stop": ep.metrics.false_alarm_fail_to_stop,
                "duration_seconds": round(ep.metrics.duration_seconds, 2),
                "verifier_detail": ep.verifier_detail[:300],
            }
        )
    (run_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ep_rows) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")

    print("\n================ STEP-0 DEV BASELINE SUMMARY ================", flush=True)
    print(json.dumps(all_metrics, indent=2), flush=True)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    asyncio.run(main())
