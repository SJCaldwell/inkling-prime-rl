"""Compare multiple RLM eval runs side-by-side (e.g., base vs v1 vs Stage-3 elicited).

Usage:
    uv run --no-sync python -m rlm_evals.compare base-inkling2-mini v1-inkling-prime
    uv run --no-sync python -m rlm_evals.compare --all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rlm_evals.run_eval import RESULTS_ROOT, _summarize_benchmark


def _load_run_summary(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    # Reconstruct summary on the fly even for in-progress runs
    by_bench: dict[str, list[dict[str, Any]]] = {}
    model = "?"
    provider = "?"
    for bench_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        for jf in sorted(bench_dir.glob("*.json")):
            row = json.loads(jf.read_text(encoding="utf-8"))
            by_bench.setdefault(bench_dir.name, []).append(row)
            model = row.get("model", model)
            provider = row.get("provider", provider)
    return {
        "run_name": run_dir.name,
        "provider": provider,
        "model": model,
        "benchmarks": {b: _summarize_benchmark(rows) for b, rows in by_bench.items()},
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Compare RLM eval runs side-by-side.")
    p.add_argument("runs", nargs="*", help="Run folder names under rlm_evals/results/ (or paths)")
    p.add_argument("--all", action="store_true", help="Compare all runs under --results-dir")
    p.add_argument("--results-dir", default=str(RESULTS_ROOT))
    args = p.parse_args()

    root = Path(args.results_dir)
    if args.all or not args.runs:
        if not root.exists():
            print(f"No results directory found at {root}")
            return 1
        run_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    else:
        run_dirs = [Path(r) if Path(r).exists() else (root / r) for r in args.runs]

    if not run_dirs:
        print("No eval runs found yet.")
        return 1

    summaries = [_load_run_summary(d) for d in run_dirs]
    benchmarks = sorted({b for s in summaries for b in s.get("benchmarks", {})})

    print("| Benchmark | Run | Model | N | Score% | Exact% | T1Unk% | ToolErr% | Turns | Sub/ep | SubUsed% | WallP50 |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bench in benchmarks:
        for s in summaries:
            st = s.get("benchmarks", {}).get(bench)
            if not st or st.get("n", 0) == 0:
                continue
            print(
                f"| {bench} | {s['run_name']} | {s.get('model', '?')} | {st['n']} | "
                f"{st['score_pct']:.2f} | {st['exact_pct']:.2f} | {st['t1_unk_pct']:.2f} | "
                f"{st['tool_err_pct']:.2f} | {st['avg_turns']:.2f} | "
                f"{st['avg_subagent_calls']:.2f} | {st.get('subagent_used_pct', 0.0):.1f} | "
                f"{st['wall_p50_s']:.1f}s |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
