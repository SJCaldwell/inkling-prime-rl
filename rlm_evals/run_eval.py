"""CLI runner for the RLM paper benchmarks via headless `prime-agent`.

Examples:
    # Base Inkling-2-Mini in prime-agent:
    uv run --no-sync python -m rlm_evals.run_eval \\
        --provider modal-inkling \\
        --model thinkingmachines/Inkling-2-Mini \\
        --benchmarks s_niah,oolong,oolong_pairs,codeqa \\
        --limit 10 \\
        --run-name base-inkling2-mini

    # Shipped v1 LoRA adapter in prime-agent:
    uv run --no-sync python -m rlm_evals.run_eval \\
        --provider modal-inkling \\
        --model inkling-prime-v1 \\
        --benchmarks s_niah,oolong,oolong_pairs,codeqa \\
        --limit 10 \\
        --run-name v1-inkling-prime
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
from typing import Any

from rlm_evals.datasets import ALL_BENCHMARKS, DEFAULT_BENCHMARKS, load_benchmark
from rlm_evals.prime_runner import DEFAULT_PRIME_BIN, run_prime_task
from rlm_evals.types import EvalTask

RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RLM paper benchmarks through headless prime-agent.")
    p.add_argument("--provider", default="modal-inkling", help="prime-agent provider name (default: modal-inkling)")
    p.add_argument("--model", required=True, help="Model ID configured in prime-agent (e.g. inkling-prime-v1)")
    p.add_argument(
        "--benchmarks",
        default=",".join(DEFAULT_BENCHMARKS),
        help=f"Comma-separated benchmarks from: {', '.join(ALL_BENCHMARKS)} (default: {','.join(DEFAULT_BENCHMARKS)})",
    )
    p.add_argument("--limit", type=int, default=None, help="Max tasks per benchmark (None = full split)")
    p.add_argument("--run-name", default=None, help="Output folder name under rlm_evals/results/ (auto-generated if omitted)")
    p.add_argument("--results-dir", default=str(RESULTS_ROOT), help="Root directory for saved results")
    p.add_argument("--concurrency", type=int, default=4, help="Max concurrent prime-agent subprocesses (default: 4)")
    p.add_argument("--timeout", type=int, default=420, help="Per-task wall-clock timeout in seconds (default: 420)")
    p.add_argument("--resume", action="store_true", help="Skip tasks that already have a saved .json result")
    p.add_argument("--prime-bin", default=DEFAULT_PRIME_BIN, help="Path to prime-agent executable")
    p.add_argument("--thinking", default=None, help="Optional prime-agent --thinking level")
    p.add_argument("--api-key", default=None, help="Optional API key override passed to prime-agent")
    p.add_argument("--append-system-prompt", default=None, help="Optional text appended to prime-agent system prompt")
    p.add_argument("--sniah-tokens", type=int, default=65536, help="Target token length for S-NIAH (default: 65536)")
    p.add_argument("--oolong-len", type=int, default=131072, help="OOLONG trec_coarse context_len (default: 131072)")
    p.add_argument("--oolong-pairs-len", type=int, default=32768, help="OOLONG-Pairs context_len (default: 32768)")
    p.add_argument("--bc-docs", type=int, default=100, help="Docs per BrowseComp-Plus query (default: 100; 1000 for Table 1)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for synthetic/sampled tasks")
    p.add_argument("--dry-run", action="store_true", help="Load/cache datasets and print task counts without running prime-agent")
    return p.parse_args()


def _summarize_benchmark(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    scores = [float(r["score"]) for r in rows]
    exacts = [float(r["exact_match"]) for r in rows]
    turns = [int(r["telemetry"]["turns"]) for r in rows]
    walls = [float(r["telemetry"]["wall_seconds"]) for r in rows]
    t1_unk = [1.0 if r["telemetry"].get("turn1_unknown_tool") else 0.0 for r in rows]
    tool_calls = sum(int(r["telemetry"].get("tool_calls", 0)) for r in rows)
    tool_errors = sum(int(r["telemetry"].get("tool_errors", 0)) for r in rows)
    spawns = [
        int(r["telemetry"].get("subagent_spawn_calls", 0)) + int(r["telemetry"].get("subagent_spawn_many_calls", 0))
        for r in rows
    ]
    tokens = [int(r["telemetry"].get("total_tokens", 0)) for r in rows]
    timeouts = sum(1 for r in rows if r["telemetry"].get("timed_out"))
    return {
        "n": n,
        "score_pct": round(100.0 * sum(scores) / n, 2),
        "exact_pct": round(100.0 * sum(exacts) / n, 2),
        "t1_unk_pct": round(100.0 * sum(t1_unk) / n, 2),
        "tool_err_pct": round(100.0 * tool_errors / max(tool_calls, 1), 2),
        "avg_turns": round(sum(turns) / n, 2),
        "avg_subagent_calls": round(sum(spawns) / n, 2),
        "subagent_used_pct": round(100.0 * sum(1 for s in spawns if s > 0) / n, 1),
        "avg_tokens": int(round(sum(tokens) / n)),
        "wall_p50_s": round(statistics.median(walls), 1),
        "wall_mean_s": round(sum(walls) / n, 1),
        "timeouts": timeouts,
    }


async def _run_all(args: argparse.Namespace, run_name: str, out_dir: Path, all_tasks: list[EvalTask]) -> None:
    sem = asyncio.Semaphore(max(1, args.concurrency))
    completed = 0
    total = len(all_tasks)
    lock = asyncio.Lock()

    async def _worker(task: EvalTask) -> dict[str, Any]:
        nonlocal completed
        result_path = out_dir / task.benchmark / f"{task.task_id}.json"
        if args.resume and result_path.exists():
            data = json.loads(result_path.read_text(encoding="utf-8"))
            async with lock:
                completed += 1
                print(
                    f"[{completed:3d}/{total}] RESUME {task.benchmark:14s} {task.task_id:28s} "
                    f"score={data['score']:.3f} turns={data['telemetry']['turns']}"
                )
            return data

        async with sem:
            res = await run_prime_task(
                task,
                run_name=run_name,
                provider=args.provider,
                model=args.model,
                out_dir=out_dir,
                prime_bin=args.prime_bin,
                timeout_seconds=args.timeout,
                thinking=args.thinking,
                api_key=args.api_key,
                append_system_prompt=args.append_system_prompt,
            )
        data = res.to_dict()
        async with lock:
            completed += 1
            t = res.telemetry
            spawns = t.subagent_spawn_calls + t.subagent_spawn_many_calls
            flag = " [TIMEOUT]" if t.timed_out else (f" [ERR]" if res.error else "")
            print(
                f"[{completed:3d}/{total}] {task.benchmark:14s} {task.task_id:28s} "
                f"score={res.score:.3f} exact={int(res.exact_match)} "
                f"turns={t.turns:2d} sub={spawns:2d} t1_unk={int(t.turn1_unknown_tool)} "
                f"err={t.tool_errors} {t.wall_seconds:5.1f}s{flag}",
                flush=True,
            )
        return data

    rows = await asyncio.gather(*(_worker(t) for t in all_tasks))

    by_bench: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_bench.setdefault(row["benchmark"], []).append(row)

    summary_path = out_dir / "summary.json"
    merged_benchmarks: dict[str, Any] = {}
    if args.resume and summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("benchmarks"), dict):
                merged_benchmarks.update(prev["benchmarks"])
        except json.JSONDecodeError:
            pass
    for b, b_rows in by_bench.items():
        merged_benchmarks[b] = _summarize_benchmark(b_rows)

    summary = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provider": args.provider,
        "model": args.model,
        "thinking": args.thinking,
        "limit": args.limit,
        "benchmarks": merged_benchmarks,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"RUN SUMMARY: {run_name}  ({args.provider} / {args.model})")
    print("=" * 96)
    header = f"{'Benchmark':15s} {'N':>3s} {'Score%':>7s} {'Exact%':>7s} {'T1Unk%':>7s} {'ToolErr%':>8s} {'Turns':>6s} {'Sub/ep':>7s} {'WallP50':>8s}"
    print(header)
    print("-" * len(header))
    for b, st in summary["benchmarks"].items():
        print(
            f"{b:15s} {st['n']:3d} {st['score_pct']:7.2f} {st['exact_pct']:7.2f} "
            f"{st['t1_unk_pct']:7.2f} {st['tool_err_pct']:8.2f} {st['avg_turns']:6.2f} "
            f"{st['avg_subagent_calls']:7.2f} {st['wall_p50_s']:7.1f}s"
        )
    print(f"\nSaved full traces + summary to: {out_dir}")


def main() -> int:
    args = _parse_args()
    bench_names = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in bench_names:
        if b not in ALL_BENCHMARKS:
            print(f"Unknown benchmark: {b!r}. Valid: {', '.join(ALL_BENCHMARKS)}", file=sys.stderr)
            return 2

    all_tasks: list[EvalTask] = []
    for b in bench_names:
        print(f"Loading benchmark '{b}' (limit={args.limit})...", flush=True)
        tasks = load_benchmark(
            b,
            limit=args.limit,
            sniah_tokens=args.sniah_tokens,
            oolong_len=args.oolong_len,
            oolong_pairs_len=args.oolong_pairs_len,
            bc_docs=args.bc_docs,
            seed=args.seed,
        )
        avg_chars = int(sum(t.context_chars for t in tasks) / max(len(tasks), 1))
        print(f"  -> loaded {len(tasks)} tasks (avg context {avg_chars:,} chars)", flush=True)
        all_tasks.extend(tasks)

    if args.dry_run:
        print(f"\nDry run complete: {len(all_tasks)} total tasks cached and ready.")
        return 0

    safe_model = args.model.replace("/", "_").replace(":", "_")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{safe_model}_{stamp}"
    out_dir = Path(args.results_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_name": run_name,
        "provider": args.provider,
        "model": args.model,
        "benchmarks": bench_names,
        "limit": args.limit,
        "sniah_tokens": args.sniah_tokens,
        "oolong_len": args.oolong_len,
        "oolong_pairs_len": args.oolong_pairs_len,
        "bc_docs": args.bc_docs,
        "thinking": args.thinking,
        "timeout": args.timeout,
        "concurrency": args.concurrency,
    }
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    asyncio.run(_run_all(args, run_name, out_dir, all_tasks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
