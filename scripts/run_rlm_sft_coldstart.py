"""Stage 3a: Context-Distilled SFT Cold-Start for prime-agent RLM fluency.

Pipeline (all 3 phases resumable & cached under `artifacts/runs/<run_name>/`):
1. Collect execution-verified gold trajectories from `thinkingmachines/Inkling-2-Small`
   inside `LocalSandboxPool` using a temporary idiom scaffold (`rlm.spawn_many`,
   `await rlm.end_turn()`, `rlm.inbox.read()`, `.session_name`, cwd-relative `work/`,
   zero `asyncio.sleep()`), strictly rejection-filtered for zero errors & verified pass.
2. Strip the temporary scaffold via exact TITO prefix splicing (`clean_prompt + seg[P_hint:]`)
   so assistant & tool tokens are NEVER retokenized, and run gentle SFT warm-started from
   `inkling-prime-v1` (`stage2-step17`).
3. Evaluate BOTH `v1` (pre-SFT) and `stage3a-sft` (post-SFT) on the strictly disjoint unseen
   Dev domain (`supply_chain_dispatches` + unseen research entities + inline negative controls)
   with ZERO prompt hints to prove Step-0 prior support jumped cleanly before Stage 3b RLVR!
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import json
import logging
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import tinker

from inkling_prime_rl.prime_surface import (
    DEFAULT_INLINE_OUTPUT_CAP_CHARS,
    build_root_system_prompt,
    build_subagent_system_prompt,
    get_prime_agent_tools,
)
from inkling_prime_rl.rollout import (
    EpisodeResult,
    RolloutConfig,
    TaskSpec,
    TinkerSamplingBackend,
    run_episode,
)
from inkling_prime_rl.sandbox_pool import LocalSandboxPool
from inkling_prime_rl.tasks.rlm_elicitation import (
    build_rlm_elicitation_dev_pool,
    make_depth1_worker_task,
    make_inline_routing_task,
    make_multihop_research_task,
    make_semantic_mapreduce_linear_task,
    make_semantic_mapreduce_pairs_task,
)
from inkling_prime_rl.telemetry import compute_agentic_metrics
from inkling_prime_rl.tito import TITOSegment, TITOTrajectoryBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("stage3a_rlm_sft")

DEFAULT_V1_STATE = (
    "tinker://67483295-202a-5bfc-b2db-0cb52942c250:train:0/weights/"
    "stage2-turn1-focused-rlvr-from-ckpt0025-ckpt-final-step17"
)
DEFAULT_TEACHER_MODEL = "thinkingmachines/Inkling-2-Small"
DEFAULT_ENV_PATHS = (
    Path("/Users/shane/dev/inkling-prime-rl/.env"),
    Path("/Users/shane/dev/rlvr-single-turn-lab/.env"),
)

# Temporary scaffolds injected ONLY during teacher trajectory collection, stripped before SFT!
ROOT_FANOUT_SCAFFOLD = (
    "Use clean event-driven subagent orchestration for this task:\n"
    "- Write shards inside a cwd-relative `work/` directory (never `/tmp/`). Size shards around 50-70 items "
    "(or 8-12 candidate documents) per child so each worker finishes fast.\n"
    "- Launch all parallel workers in ONE call using `handles = await rlm.spawn_many(specs, max_concurrency=8)`.\n"
    "- Immediately yield with `await rlm.end_turn()` — NEVER call `asyncio.sleep()` or `time.sleep()`.\n"
    "- On `[inbox ...]` wakeup, drain `msgs = await rlm.inbox.read()` and snapshot `rows = await rlm.collect(timeout_ms=0)` "
    "checking `r.session_name` (never `r.name`). If any child is still running, call `await rlm.end_turn()` again.\n"
    "- Tell each worker to write valid JSON to `work/out_XX.json`, assert 100% coverage, send a 1-line "
    "`await agent_message.send('Done', receiver_role='parent')`, and stop.\n"
    "- Do not reference these operational guidelines in your reasoning or final answer."
)

DEPTH1_WORKER_SCAFFOLD = (
    "Complete this worker shard cleanly and fast:\n"
    "- In Turn 1, read the shard JSON in `python_repl` and inspect all items.\n"
    "- In Turn 2, write the complete, semantically accurate JSON mapping to the requested cwd-relative output path, "
    "assert exact ID coverage and valid labels, call `await agent_message.send('Done', receiver_role='parent')`, "
    "and then stop with a concise 1-line confirmation (<= 3 turns total).\n"
    "- Never write to `/tmp/` and do not reference these operational guidelines in your reasoning."
)

INLINE_ROUTING_SCAFFOLD = (
    "This is a straightforward symbolic CSV query: solve it directly in `python_repl` in 1-2 turns "
    "WITHOUT calling `rlm.spawn` or `rlm.spawn_many`. Do not mention these guidelines in your reasoning."
)

FORBIDDEN_HINT_PHRASES = (
    "operational guidelines",
    "these guidelines",
    "these instructions say",
    "the guidelines state",
)


def load_env() -> None:
    for env_path in DEFAULT_ENV_PATHS:
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def splice_strip_scaffold(
    *,
    seg: TITOSegment,
    task: TaskSpec,
    inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
) -> tuple[list[int], list[float]]:
    """Strip the temporary collection scaffold by replacing only Span 0 (`prompt`) with clean tokens.

    Preserves every assistant, tool-stdout, tool-error, and `[inbox ...]` wakeup token verbatim
    (zero retokenization drift!).
    """
    if not seg.tagged_spans or seg.tagged_spans[0].kind != "prompt":
        raise ValueError("Expected segment to start with a 'prompt' TaggedTokenSpan")
    hint_prompt_end = seg.tagged_spans[0].end

    clean_sys = (
        build_subagent_system_prompt(inline_cap_chars=inline_cap_chars, extra_instructions=None)
        if task.agent_role == "depth1_worker"
        else build_root_system_prompt(inline_cap_chars=inline_cap_chars, extra_instructions=None)
    )
    clean_builder = TITOTrajectoryBuilder()
    clean_prompt_tokens = clean_builder.start(
        system_prompt=clean_sys,
        user_prompt=task.prompt,
        tools=get_prime_agent_tools(),
    )

    tail_tokens = list(seg.tokens[hint_prompt_end:])
    tail_mask = [float(m) for m in seg.loss_mask[hint_prompt_end:]]
    sft_tokens = list(clean_prompt_tokens) + tail_tokens
    sft_weights = [0.0] * len(clean_prompt_tokens) + tail_mask
    assert len(sft_tokens) == len(sft_weights)
    return sft_tokens, sft_weights


def record_to_sft_datum(tokens: list[int], weights: list[float]) -> tinker.Datum:
    """Convert `(tokens, weights)` into a Tinker `cross_entropy` SFT `Datum` (shifted by 1)."""
    input_ids = tokens[:-1]
    target_ids = tokens[1:]
    w_shifted = [float(x) for x in weights[1:]]
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_ids),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=target_ids, dtype="int64", shape=[len(target_ids)]),
            "weights": tinker.TensorData(data=w_shifted, dtype="float32", shape=[len(w_shifted)]),
        },
    )


def _passes_rejection_filter(ep: EpisodeResult, task: TaskSpec, tokenizer: Any) -> tuple[bool, str]:
    m = ep.metrics
    if not ep.passed:
        return False, f"failed verifier ({ep.verifier_detail[:80]})"
    if len(ep.segments) != 1:
        return False, f"expected 1 segment, got {len(ep.segments)}"
    if m.turn1_unknown_tool or m.unknown_tool_calls > 0:
        return False, f"unknown tool calls={m.unknown_tool_calls}"
    if m.tool_errors > 0:
        return False, f"tool_errors={m.tool_errors}"
    if m.sleep_poll_calls > 0:
        return False, f"sleep_poll_calls={m.sleep_poll_calls}"
    if m.tmp_path_leaks > 0:
        return False, f"tmp_path_leaks={m.tmp_path_leaks}"
    if m.rlm_attr_errors > 0:
        return False, f"rlm_attr_errors={m.rlm_attr_errors}"

    if task.pool_name in ("rlm_mapreduce_linear", "rlm_mapreduce_pairs", "rlm_multihop_research"):
        if m.rlm_spawn_many_calls < 1:
            return False, "did not use rlm.spawn_many"
        if m.rlm_end_turn_calls < 1:
            return False, "did not use rlm.end_turn"
        if m.subagents_failed > 0 or m.subagents_completed < 2:
            return False, f"subagents completed={m.subagents_completed} failed={m.subagents_failed}"
    elif task.pool_name == "rlm_depth1_worker":
        if m.turns > 4:
            return False, f"depth1_worker too many turns ({m.turns})"
    elif task.pool_name == "rlm_routing_inline":
        if m.sub_calls > 0:
            return False, f"over-spawned on inline task (sub_calls={m.sub_calls})"
        if m.turns > 3:
            return False, f"inline task too many turns ({m.turns})"

    # Ensure assistant spans never echo the temporary scaffold
    seg = ep.segments[0]
    asst_toks = [
        tok
        for sp in seg.tagged_spans
        if sp.kind == "assistant"
        for tok in seg.tokens[sp.start : sp.end]
    ]
    decoded = tokenizer.decode(asst_toks).lower()
    for phrase in FORBIDDEN_HINT_PHRASES:
        if phrase in decoded:
            return False, f"leaked hint phrase {phrase!r} in assistant tokens"

    return True, "accepted"


async def collect_teacher_dataset(
    *,
    sc: tinker.ServiceClient,
    teacher_model: str,
    dataset_path: Path,
    concurrency: int = 6,
    targets: dict[str, int],
) -> list[dict[str, Any]]:
    """Collect and strictly filter execution-verified context-distilled SFT traces."""
    accepted: list[dict[str, Any]] = []
    if dataset_path.exists():
        with dataset_path.open("r", encoding="utf-8", newline="\n") as f:
            accepted = [json.loads(ln) for ln in f if ln.strip()]
        log.info("Loaded %d previously accepted SFT traces from %s", len(accepted), dataset_path)

    counts_by_pool: dict[str, int] = {}
    seen_task_ids: set[str] = set()
    for rec in accepted:
        p = str(rec["pool_name"])
        counts_by_pool[p] = counts_by_pool.get(p, 0) + 1
        seen_task_ids.add(str(rec["task_id"]))

    if all(counts_by_pool.get(p, 0) >= tgt for p, tgt in targets.items()):
        log.info("All target SFT trace quotas already met: %s", counts_by_pool)
        return accepted

    teacher_client = sc.create_sampling_client(base_model=teacher_model)
    policy = TinkerSamplingBackend(teacher_client, model_name=teacher_model)
    tokenizer = TITOTrajectoryBuilder().renderer.tokenizer

    # Build a generous candidate queue per pool (2.5x target to allow strict rejection filtering)
    generators = {
        "rlm_mapreduce_linear": (make_semantic_mapreduce_linear_task, 20_000, ROOT_FANOUT_SCAFFOLD, 14),
        "rlm_mapreduce_pairs": (make_semantic_mapreduce_pairs_task, 21_000, ROOT_FANOUT_SCAFFOLD, 14),
        "rlm_multihop_research": (make_multihop_research_task, 22_000, ROOT_FANOUT_SCAFFOLD, 14),
        "rlm_depth1_worker": (make_depth1_worker_task, 23_000, DEPTH1_WORKER_SCAFFOLD, 6),
        "rlm_routing_inline": (make_inline_routing_task, 24_000, INLINE_ROUTING_SCAFFOLD, 6),
    }

    pool = LocalSandboxPool(pool_size=max(concurrency, 8))
    await pool.start()
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    try:
        for pool_name, target_n in targets.items():
            if counts_by_pool.get(pool_name, 0) >= target_n:
                continue
            gen_fn, seed_base, scaffold, max_turns = generators[pool_name]
            max_attempts = max(target_n * 3, target_n + 6)
            log.info(
                "Collecting pool=%s (have %d/%d, up to %d candidates) using %s...",
                pool_name,
                counts_by_pool.get(pool_name, 0),
                target_n,
                max_attempts,
                teacher_model,
            )

            next_idx = 0
            while counts_by_pool.get(pool_name, 0) < target_n and next_idx < max_attempts:
                need = target_n - counts_by_pool.get(pool_name, 0)
                batch_n = min(concurrency, max(need + 2, 3), max_attempts - next_idx)
                batch_tasks: list[TaskSpec] = []
                for _ in range(batch_n):
                    base_task = gen_fn(seed=seed_base + next_idx, split="train")
                    next_idx += 1
                    if base_task.task_id in seen_task_ids:
                        continue
                    hinted_task = replace(base_task, extra_system_instructions=scaffold)
                    batch_tasks.append(hinted_task)
                if not batch_tasks:
                    break

                async def _run_one(htask: TaskSpec) -> None:
                    async with sem:
                        ep = await run_episode(
                            htask,
                            policy=policy,
                            sandbox_pool=pool,
                            config=RolloutConfig(
                                max_turns=max_turns,
                                max_tokens_per_turn=12_288,
                                temperature=0.6,
                                subagent_max_turns=5,
                                subagent_max_tokens_per_turn=6_144,
                                subagent_temperature=0.4,
                                max_sub_calls_per_episode=12,
                                end_turn_wait_timeout_s=180.0,
                                inbox_coalesce_s=0.4,
                                apply_reward_shaping=False,
                            ),
                        )
                    ok, reason = _passes_rejection_filter(ep, htask, tokenizer)
                    async with lock:
                        seen_task_ids.add(htask.task_id)
                        m = ep.metrics
                        log.info(
                            "  [%s] %s -> %s (%s) turns=%d kids=%d sm=%d et=%d inb=%d sleep=%d err=%d %.1fs",
                            pool_name,
                            htask.task_id,
                            "ACCEPT" if ok else "REJECT",
                            reason,
                            m.turns,
                            m.sub_calls,
                            m.rlm_spawn_many_calls,
                            m.rlm_end_turn_calls,
                            m.rlm_inbox_read_calls,
                            m.sleep_poll_calls,
                            m.tool_errors,
                            m.duration_seconds,
                        )
                        if ok and counts_by_pool.get(pool_name, 0) < target_n:
                            clean_task = replace(htask, extra_system_instructions=None)
                            sft_toks, sft_weights = splice_strip_scaffold(
                                seg=ep.segments[0],
                                task=clean_task,
                            )
                            rec = {
                                "task_id": htask.task_id,
                                "pool_name": pool_name,
                                "agent_role": htask.agent_role,
                                "turns": m.turns,
                                "sub_calls": m.sub_calls,
                                "rlm_spawn_many_calls": m.rlm_spawn_many_calls,
                                "rlm_end_turn_calls": m.rlm_end_turn_calls,
                                "rlm_inbox_read_calls": m.rlm_inbox_read_calls,
                                "total_tokens": len(sft_toks),
                                "trainable_tokens": int(sum(1 for w in sft_weights if w > 0.0)),
                                "tokens": sft_toks,
                                "weights": sft_weights,
                            }
                            accepted.append(rec)
                            counts_by_pool[pool_name] = counts_by_pool.get(pool_name, 0) + 1
                            with dataset_path.open("a", encoding="utf-8") as fout:
                                fout.write(json.dumps(rec) + "\n")

                await asyncio.gather(*(_run_one(t) for t in batch_tasks))
    finally:
        await pool.close()

    log.info("SFT collection complete: total=%d breakdown=%s", len(accepted), counts_by_pool)
    return accepted


async def run_sft_warmstart(
    *,
    sc: tinker.ServiceClient,
    resume_state: str,
    records: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    ckpt_name: str,
    run_dir: Path,
) -> tuple[str, Any]:
    """Run gentle cross-entropy SFT warm-start on top of `inkling-prime-v1`."""
    if not records:
        raise RuntimeError("No SFT records available to train on!")
    log.info(
        "Warm-starting Tinker SFT from %s on %d traces (%d epochs, bs=%d, lr=%.1e)...",
        resume_state,
        len(records),
        epochs,
        batch_size,
        lr,
    )
    tc = await sc.create_training_client_from_state(path=resume_state)

    datums = [record_to_sft_datum(r["tokens"], r["weights"]) for r in records]
    rng = random.Random(42)
    total_steps = epochs * math.ceil(len(datums) / batch_size)
    step = 0
    sft_log: list[dict[str, Any]] = []

    for ep_idx in range(epochs):
        order = list(range(len(datums)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            batch = [datums[i] for i in batch_ids]
            # Cosine LR schedule from lr down to 0.2 * lr
            frac = step / max(total_steps - 1, 1)
            cur_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * frac)))

            fwdbwd_fut = tc.forward_backward(batch, loss_fn="cross_entropy")
            optim_fut = tc.optim_step(
                tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8)
            )
            fwdbwd_res = await fwdbwd_fut
            await optim_fut

            loss_val = float(fwdbwd_res.metrics.get("loss:sum", 0.0)) / max(
                1.0,
                sum(sum(d.loss_fn_inputs["weights"].data) for d in batch),
            )
            step += 1
            row = {"step": step, "epoch": ep_idx + 1, "lr": round(cur_lr, 8), "nll": round(loss_val, 4), "bs": len(batch)}
            sft_log.append(row)
            log.info("  SFT step %2d/%d (ep %d) lr=%.2e mean_nll=%.4f", step, total_steps, ep_idx + 1, cur_lr, loss_val)

    save_out = await tc.save_state(name=ckpt_name)
    durable_path = str(save_out.path)
    sampling_client = await tc.save_weights_and_get_sampling_client(name=f"{ckpt_name}-sampler")
    (run_dir / "sft_train_log.json").write_text(
        json.dumps({"durable_checkpoint": durable_path, "steps": sft_log}, indent=2),
        encoding="utf-8",
    )
    log.info("Saved durable SFT cold-start checkpoint: %s", durable_path)
    return durable_path, sampling_client


async def eval_unseen_dev(
    *,
    label: str,
    sampling_client: Any,
    model_name: str,
    dev_tasks: list[TaskSpec],
    concurrency: int = 6,
) -> dict[str, Any]:
    """Evaluate a checkpoint on our strictly unseen `supply_chain_dispatches` Dev pool (NO hints!)."""
    policy = TinkerSamplingBackend(sampling_client, model_name=model_name)
    pool = LocalSandboxPool(pool_size=max(concurrency, 8))
    await pool.start()
    sem = asyncio.Semaphore(concurrency)

    async def _run_one(task: TaskSpec) -> EpisodeResult:
        async with sem:
            return await run_episode(
                task,
                policy=policy,
                sandbox_pool=pool,
                config=RolloutConfig(
                    max_turns=16,
                    max_tokens_per_turn=12_288,
                    temperature=0.7,
                    subagent_max_turns=5,
                    subagent_max_tokens_per_turn=6_144,
                    subagent_temperature=0.4,
                    max_sub_calls_per_episode=12,
                    end_turn_wait_timeout_s=180.0,
                    inbox_coalesce_s=0.4,
                    apply_reward_shaping=False,
                ),
            )

    try:
        episodes = list(await asyncio.gather(*(_run_one(t) for t in dev_tasks)))
    finally:
        await pool.close()

    gauges = compute_agentic_metrics(episodes)
    by_pool: dict[str, dict[str, float]] = {}
    for pname in sorted({e.pool_name for e in episodes}):
        sub = [e for e in episodes if e.pool_name == pname]
        by_pool[pname] = {
            "n": len(sub),
            "pass_rate": round(sum(1 for e in sub if e.passed) / len(sub), 4),
            "mean_reward": round(sum(e.raw_reward for e in sub) / len(sub), 4),
            "avg_turns": round(sum(e.metrics.turns for e in sub) / len(sub), 2),
            "avg_sub_calls": round(sum(e.metrics.sub_calls for e in sub) / len(sub), 2),
            "spawn_many_eps": sum(1 for e in sub if e.metrics.rlm_spawn_many_calls > 0),
            "end_turn_eps": sum(1 for e in sub if e.metrics.rlm_end_turn_calls > 0),
            "sleep_poll_eps": sum(1 for e in sub if e.metrics.sleep_poll_calls > 0),
        }

    summary = {
        "label": label,
        "overall_pass_rate": round(sum(1 for e in episodes if e.passed) / len(episodes), 4),
        "overall_mean_reward": round(sum(e.raw_reward for e in episodes) / len(episodes), 4),
        "gauges": {k: round(v, 4) for k, v in gauges.items()},
        "by_pool": by_pool,
    }
    log.info(
        "DEV EVAL [%s]: pass=%.1f%% reward=%.3f | spawn_many=%.0f%% end_turn=%.0f%% inbox_read=%.0f%% sleep_poll=%.0f%% attr_err=%.0f%% tmp_leak=%.0f%% t1_unk=%.0f%%",
        label,
        100.0 * summary["overall_pass_rate"],
        summary["overall_mean_reward"],
        100.0 * gauges["rlm/spawn_many_rate"],
        100.0 * gauges["rlm/end_turn_rate"],
        100.0 * gauges["rlm/inbox_read_rate"],
        100.0 * gauges["rlm/sleep_poll_rate"],
        100.0 * gauges["rlm/attr_error_rate"],
        100.0 * gauges["rlm/tmp_path_leak_rate"],
        100.0 * gauges["agent/turn1_unknown_tool_rate"],
    )
    return summary


async def async_main(args: argparse.Namespace) -> None:
    load_env()
    assert os.environ.get("TINKER_API_KEY"), "TINKER_API_KEY missing"

    run_dir = Path("artifacts/runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = run_dir / "sft_dataset.jsonl"

    sc = tinker.ServiceClient()

    targets = {
        "rlm_mapreduce_linear": args.n_linear,
        "rlm_mapreduce_pairs": args.n_pairs,
        "rlm_multihop_research": args.n_research,
        "rlm_depth1_worker": args.n_depth1,
        "rlm_routing_inline": args.n_inline,
    }

    records = await collect_teacher_dataset(
        sc=sc,
        teacher_model=args.teacher_model,
        dataset_path=dataset_path,
        concurrency=args.concurrency,
        targets=targets,
    )
    if args.collect_only:
        return

    durable_ckpt, sft_sampler = await run_sft_warmstart(
        sc=sc,
        resume_state=args.resume_state,
        records=records,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        ckpt_name=f"{args.run_name}-ckpt",
        run_dir=run_dir,
    )

    # Unseen Dev evaluation: before (`v1`) vs after (`stage3a-sft`) on `supply_chain_dispatches`
    dev_tasks = build_rlm_elicitation_dev_pool(
        n_linear=3,
        n_pairs=3,
        n_research=2,
        n_depth1_worker=2,
        n_inline_routing=2,
        base_seed=90_000,
    )

    v1_tc = await sc.create_training_client_from_state(path=args.resume_state)
    v1_sampler = await v1_tc.save_weights_and_get_sampling_client(name="v1-eval-tmp-sampler")

    v1_dev = await eval_unseen_dev(
        label="v1_pre_sft",
        sampling_client=v1_sampler,
        model_name="inkling-prime-v1",
        dev_tasks=dev_tasks,
        concurrency=args.concurrency,
    )
    sft_dev = await eval_unseen_dev(
        label="stage3a_post_sft",
        sampling_client=sft_sampler,
        model_name="stage3a-rlm-sft",
        dev_tasks=dev_tasks,
        concurrency=args.concurrency,
    )

    report = {
        "run_name": args.run_name,
        "teacher_model": args.teacher_model,
        "resume_state": args.resume_state,
        "sft_checkpoint": durable_ckpt,
        "num_sft_traces": len(records),
        "v1_dev": v1_dev,
        "sft_dev": sft_dev,
    }
    (run_dir / "stage3a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ STAGE 3A BEFORE vs AFTER (UNSEEN DEV DOMAIN) ================")
    for k in (
        "rlm/spawn_many_rate",
        "rlm/end_turn_rate",
        "rlm/inbox_read_rate",
        "rlm/sleep_poll_rate",
        "rlm/tmp_path_leak_rate",
        "rlm/attr_error_rate",
        "agent/turn1_unknown_tool_rate",
        "agent/tool_error_rate",
    ):
        print(f"  {k:32s}: v1={v1_dev['gauges'][k]*100:5.1f}%  ->  sft={sft_dev['gauges'][k]*100:5.1f}%")
    print(f"  {'overall_pass_rate':32s}: v1={v1_dev['overall_pass_rate']*100:5.1f}%  ->  sft={sft_dev['overall_pass_rate']*100:5.1f}%")
    print(f"  {'overall_mean_reward':32s}: v1={v1_dev['overall_mean_reward']:6.3f}  ->  sft={sft_dev['overall_mean_reward']:6.3f}")
    print(f"\nDurable Stage 3a SFT checkpoint:\n  {durable_ckpt}")


def main() -> int:
    p = argparse.ArgumentParser(description="Stage 3a Context-Distilled RLM SFT Cold-Start")
    p.add_argument("--run-name", default="stage3a-rlm-sft-coldstart-v1")
    p.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--resume-state", default=DEFAULT_V1_STATE)
    p.add_argument("--n-linear", type=int, default=7)
    p.add_argument("--n-pairs", type=int, default=7)
    p.add_argument("--n-research", type=int, default=5)
    p.add_argument("--n-depth1", type=int, default=8)
    p.add_argument("--n-inline", type=int, default=5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--collect-only", action="store_true")
    args = p.parse_args()
    asyncio.run(async_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
