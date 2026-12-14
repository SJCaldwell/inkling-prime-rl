"""Focused Turn-1 RLVR cleanup pass to eliminate `Tool bash not found` hallucinations.

Why this works (and why full multi-turn episode training diluted Turn 1):
- In full 20-turn episodes (~14k trainable tokens/ep), Turn 1 is only ~100 tokens (~0.4% of
  the batch), so even a turn-local negative advantage gets diluted ~225x in the batch mean.
- By running 1-turn RLVR episodes warm-started from our winning Stage-1 checkpoint (`ckpt-0025`)
  with `k1` KL anchored directly to `ckpt-0025`, 100% of the batch gradient targets Turn-1 tool
  selection (`python_repl` vs `bash`) while protecting all downstream coding/audit weights.
- Includes ~12% plain conversational prompts so the model retains clean text-only replies when
  no tool is needed, followed by the full 100-episode multi-turn held-out Dev Eval on Modal.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker
import wandb

from inkling_prime_rl.advantages import compute_batch_advantages, scale_advantages_for_length
from inkling_prime_rl.budget import INKLING2_MINI_256K_PRICING, BudgetTracker
from inkling_prime_rl.is_metrics import compute_is_metrics, extract_training_logprobs
from inkling_prime_rl.kl import apply_k1_kl_penalty, compute_kl_metrics, compute_ref_logprobs
from inkling_prime_rl.prime_surface import (
    PYTHON_REPL_TOOL_NAME,
    build_root_system_prompt,
    get_prime_agent_tools,
)
from inkling_prime_rl.rollout import RolloutConfig, TaskSpec, TinkerSamplingBackend
from inkling_prime_rl.sandbox_pool import ModalSandboxPool, ModalSandboxPoolConfig
from inkling_prime_rl.tasks.harbor import load_scale800_tasks, load_termgrade_tasks
from inkling_prime_rl.tasks.rlm_hub_adapter import (
    load_rlm_hub_dev_tasks,
    load_rlm_hub_train_tasks,
)
from inkling_prime_rl.tasks.rlm_scope import (
    make_scope_canary_fix_task,
    make_scope_false_alarm_task,
)
from inkling_prime_rl.telemetry import FlightInstrumentsV2
from inkling_prime_rl.tito import TITOTrajectoryBuilder, prepare_datum_for_loss, segment_to_datum
from inkling_prime_rl.train import run_dev_eval

HIGH_SIGNAL_RLM_FAMILIES = (
    "reward_hack_audit",
    "eval_qc_audit",
    "codebase_invariant_audit",
)

CONVERSATIONAL_PROMPTS: tuple[str, ...] = (
    "What is the difference between a process and a thread? Answer briefly.",
    "Explain what a LoRA adapter does in 3 concise bullet points.",
    "How does Python's GIL affect asyncio vs multiprocessing?",
    "In reinforcement learning, what is the purpose of a KL divergence penalty?",
    "What is the difference between precision, recall, and F1 score?",
    "Briefly explain why git rebase rewrites commit hashes while git merge does not.",
    "What does HTTP status code 429 mean and how should clients handle it?",
    "Summarize the tradeoff between TCP and UDP in two sentences.",
    "What is the difference between a mutex and a semaphore?",
    "Why can floating-point addition fail to be associative?",
    "Explain what an importance-sampling ratio measures in off-policy RL.",
    "What is the difference between deep copy and shallow copy in Python?",
    "Briefly explain what a hash collision is.",
    "What is the difference between SQL INNER JOIN and LEFT JOIN?",
    "Explain what prefix KV caching speeds up during LLM inference.",
    "What does idempotency mean in API design?",
)


@dataclass(frozen=True)
class Turn1Prompt:
    prompt_id: str
    pool: str
    user_prompt: str
    expects_tool: bool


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


def _build_turn1_pools() -> tuple[list[Turn1Prompt], list[Turn1Prompt]]:
    """Build strictly disjoint train and validation Turn-1 prompt sets."""
    print("Loading Turn-1 training & validation prompt pools...", flush=True)
    tg = load_termgrade_tasks(offset=0, limit=120, offline_only=True)
    sc = load_scale800_tasks(heldout=False, python_only=True, offset=0, limit=100)
    rlm = load_rlm_hub_train_tasks(
        count_per_family=30,
        base_seed=1_000,
        use_f1_reward=True,
        families=HIGH_SIGNAL_RLM_FAMILIES,
    )
    scope = [
        *[make_scope_canary_fix_task(seed=20_000 + i, split="train") for i in range(20)],
        *[make_scope_false_alarm_task(seed=30_000 + i, split="train") for i in range(20)],
    ]

    train_prompts: list[Turn1Prompt] = []
    for t in (*tg, *sc, *rlm, *scope):
        train_prompts.append(
            Turn1Prompt(
                prompt_id=t.task_id,
                pool=t.pool_name,
                user_prompt=t.prompt,
                expects_tool=True,
            )
        )
    # Add conversational prompts (12 train, 4 val)
    for i, text in enumerate(CONVERSATIONAL_PROMPTS[:12]):
        train_prompts.append(
            Turn1Prompt(prompt_id=f"chat_train_{i}", pool="chat", user_prompt=text, expects_tool=False)
        )

    # Disjoint Turn-1 validation set from our Dev pools + 4 unseen chat prompts
    tg_val = load_termgrade_tasks(offset=880, limit=4, offline_only=True)
    sc_val_all = load_scale800_tasks(heldout=True, python_only=True, limit=None)
    sc_val = random.Random(2026).sample(sc_val_all, min(4, len(sc_val_all)))
    rlm_val = load_rlm_hub_dev_tasks(
        count_per_family=2,
        base_seed=90_000,
        use_f1_reward=True,
        families=HIGH_SIGNAL_RLM_FAMILIES,
    )
    scope_val = [
        make_scope_canary_fix_task(seed=110_000, split="dev"),
        make_scope_false_alarm_task(seed=120_000, split="dev"),
    ]
    val_prompts: list[Turn1Prompt] = [
        Turn1Prompt(prompt_id=t.task_id, pool=t.pool_name, user_prompt=t.prompt, expects_tool=True)
        for t in (*tg_val, *sc_val, *rlm_val, *scope_val)
    ]
    for i, text in enumerate(CONVERSATIONAL_PROMPTS[12:]):
        val_prompts.append(
            Turn1Prompt(prompt_id=f"chat_val_{i}", pool="chat", user_prompt=text, expects_tool=False)
        )

    print(
        f"Turn-1 pools ready: train={len(train_prompts)}, val={len(val_prompts)}",
        flush=True,
    )
    return train_prompts, val_prompts


def _build_full_dev_eval_panel() -> list[TaskSpec]:
    """Exact same 25-task strictly disjoint held-out Dev panel used in Stage 1."""
    tg = load_termgrade_tasks(offset=880, limit=6, offline_only=True)
    all_held_sc = load_scale800_tasks(heldout=True, python_only=True, limit=None)
    sc = random.Random(2026).sample(all_held_sc, min(6, len(all_held_sc)))
    rlm = load_rlm_hub_dev_tasks(
        count_per_family=3,
        base_seed=90_000,
        use_f1_reward=True,
        families=HIGH_SIGNAL_RLM_FAMILIES,
    )
    scope = [
        make_scope_canary_fix_task(seed=110_000, split="dev"),
        make_scope_canary_fix_task(seed=110_001, split="dev"),
        make_scope_false_alarm_task(seed=120_000, split="dev"),
        make_scope_false_alarm_task(seed=120_001, split="dev"),
    ]
    return [*tg, *sc, *rlm, *scope]


def _score_turn1(parsed: Any, *, expects_tool: bool) -> tuple[float, str, bool]:
    """Return `(reward, tool_label, is_unknown_tool)` for one Turn-1 completion."""
    if parsed.parse_error:
        return 0.0, "<parse_error>", False
    if not parsed.tool_calls:
        if expects_tool:
            return 0.2, "<no_tool>", False
        return (1.0 if parsed.content_text.strip() else 0.0), "<no_tool>", False

    names = [tc.name or "<empty>" for tc in parsed.tool_calls]
    has_unknown = any(tc.name != PYTHON_REPL_TOOL_NAME for tc in parsed.tool_calls)
    if has_unknown:
        first_unk = next(tc.name or "<empty>" for tc in parsed.tool_calls if tc.name != PYTHON_REPL_TOOL_NAME)
        return 0.0, first_unk, True

    # All tool calls are `python_repl`
    all_valid_code = all(
        tc.parse_error is None
        and isinstance(tc.arguments, dict)
        and isinstance(tc.arguments.get("code"), str)
        and bool(tc.arguments["code"].strip())
        for tc in parsed.tool_calls
    )
    if not all_valid_code:
        return 0.0, "python_repl:bad_args", False
    if expects_tool:
        return 1.0, PYTHON_REPL_TOOL_NAME, False
    # Unnecessary REPL call on pure chat question (still far better than unknown tool)
    return 0.3, PYTHON_REPL_TOOL_NAME, False


async def _sample_turn1_batch(
    *,
    prompts: list[Turn1Prompt],
    group_size: int,
    sampling_client: Any,
    sys_prompt: str,
    tools: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    budget: BudgetTracker,
    is_eval: bool = False,
) -> tuple[list[list[tuple[Any, float, str, bool, int, float]]], Counter[str]]:
    """Sample `group_size` Turn-1 completions per prompt concurrently via Tinker."""
    first_builder = TITOTrajectoryBuilder()
    stop_tokens = first_builder.stop_tokens
    sem = asyncio.Semaphore(32)

    async def _sample_one_prompt(tp: Turn1Prompt):
        b0 = TITOTrajectoryBuilder()
        prompt_toks = b0.start(system_prompt=sys_prompt, user_prompt=tp.user_prompt, tools=tools)
        async with sem:
            res = await sampling_client.sample(
                tinker.ModelInput.from_ints(prompt_toks),
                num_samples=group_size,
                sampling_params=tinker.SamplingParams(
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=stop_tokens,
                ),
            )
        # First sample pays uncached prefill; subsequent samples in same group hit KV prefix cache
        group_out = []
        for idx, seq in enumerate(res.sequences):
            toks = [int(t) for t in seq.tokens]
            lps = [float(lp) for lp in (seq.logprobs or [0.0] * len(toks))]
            if not toks:
                continue
            b = TITOTrajectoryBuilder()
            b.start(system_prompt=sys_prompt, user_prompt=tp.user_prompt, tools=tools)
            parsed = b.append_assistant_turn(toks, lps)
            seg = b.finalize()[0]
            reward, label, is_unk = _score_turn1(parsed, expects_tool=tp.expects_tool)
            ent_sum = sum(-lp for lp in lps)
            if is_eval:
                budget.record_eval(
                    prompt_tokens=len(prompt_toks) if idx == 0 else 0,
                    cached_prompt_tokens=0 if idx == 0 else len(prompt_toks),
                    completion_tokens=len(toks),
                )
            else:
                budget.record_rollout(
                    prompt_tokens=len(prompt_toks) if idx == 0 else 0,
                    cached_prompt_tokens=0 if idx == 0 else len(prompt_toks),
                    completion_tokens=len(toks),
                )
            group_out.append((seg, reward, label, is_unk, len(toks), ent_sum))
        return group_out

    grouped = list(await asyncio.gather(*(_sample_one_prompt(tp) for tp in prompts)))
    counts: Counter[str] = Counter()
    for grp in grouped:
        for _, _, label, _, _, _ in grp:
            counts[label] += 1
    return grouped, counts


async def main() -> None:
    parser = argparse.ArgumentParser(description="Focused Turn-1 RLVR cleanup for Inkling-2-Mini")
    parser.add_argument(
        "--resume-state",
        type=str,
        default="tinker://c8f03bb6-aea8-58fa-91e3-676fe95dff53:train:0/weights/prod-100step-prime-verbatim-drgrpo-cispo-256k-ckpt-0025",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--kl-beta", type=float, default=0.005)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-dollars", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--run-dev-eval", action="store_true", default=True)
    parser.add_argument("--no-dev-eval", action="store_false", dest="run_dev_eval")
    parser.add_argument("--wandb-project", type=str, default="Inkling-2-Mini-prime-adapted")
    parser.add_argument("--run-name", type=str, default="stage2-turn1-focused-rlvr-from-ckpt0025")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    _load_env_keys()
    run_dir = Path("artifacts/runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_prompts, val_prompts = _build_turn1_pools()
    sys_prompt = build_root_system_prompt(verbatim=True, inline_cap_chars=20_000)
    tools = get_prime_agent_tools()

    sc = tinker.ServiceClient()
    print(f"[resume] Loading durable Stage-1 state: {args.resume_state}", flush=True)
    training_client = await sc.create_training_client_from_state(path=args.resume_state)

    init_res = await training_client.save_weights_for_sampler(
        name=f"{args.run_name}-step-0000",
        ttl_seconds=86_400,
    )
    ref_client = await sc.create_sampling_client(model_path=init_res.path)
    cur_client = ref_client

    budget = BudgetTracker(max_dollars=args.max_dollars, pricing=INKLING2_MINI_256K_PRICING)

    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="rlvr-turn1-cleanup",
            config=vars(args),
        )
    instruments = FlightInstrumentsV2(run_dir, wandb_run=wandb_run)

    rng = random.Random(args.seed)
    tool_train = [p for p in train_prompts if p.expects_tool]
    chat_train = [p for p in train_prompts if not p.expects_tool]

    def _sample_step_prompts() -> list[Turn1Prompt]:
        n_chat = max(2, args.prompts_per_step // 8)
        n_tool = args.prompts_per_step - n_chat
        chosen = rng.sample(tool_train, min(n_tool, len(tool_train))) + rng.sample(
            chat_train, min(n_chat, len(chat_train))
        )
        rng.shuffle(chosen)
        return chosen

    async def _eval_val_turn1(step_num: int) -> dict[str, float]:
        val_grouped, val_counts = await _sample_turn1_batch(
            prompts=val_prompts,
            group_size=4,
            sampling_client=cur_client,
            sys_prompt=sys_prompt,
            tools=tools,
            max_tokens=args.max_tokens,
            temperature=1.0,
            budget=budget,
            is_eval=True,
        )
        tool_eps = [item for p, grp in zip(val_prompts, val_grouped) if p.expects_tool for item in grp]
        chat_eps = [item for p, grp in zip(val_prompts, val_grouped) if not p.expects_tool for item in grp]
        all_eps = tool_eps + chat_eps
        t1_unk = sum(1 for x in all_eps if x[3]) / max(1, len(all_eps))
        tool_valid = sum(1 for x in tool_eps if x[2] == PYTHON_REPL_TOOL_NAME) / max(1, len(tool_eps))
        chat_clean = sum(1 for x in chat_eps if x[2] == "<no_tool>" and x[1] >= 1.0) / max(1, len(chat_eps))
        print(
            f"  [val step={step_num:02d}] t1_unk={t1_unk:.1%} tool_valid_repl={tool_valid:.1%} "
            f"chat_clean={chat_clean:.1%} hist={dict(val_counts)}",
            flush=True,
        )
        return {
            "val_turn1/t1_unk": t1_unk,
            "val_turn1/tool_valid_repl": tool_valid,
            "val_turn1/chat_clean": chat_clean,
        }

    # Baseline Turn-1 val check before any updates
    val0 = await _eval_val_turn1(0)
    instruments.log_eval_metrics(0, val0)

    clean_streak = 0
    steps_done = 0
    for step in range(args.steps):
        budget.begin_step()
        t0 = time.monotonic()
        batch_prompts = _sample_step_prompts()
        grouped, counts = await _sample_turn1_batch(
            prompts=batch_prompts,
            group_size=args.group_size,
            sampling_client=cur_client,
            sys_prompt=sys_prompt,
            tools=tools,
            max_tokens=args.max_tokens,
            temperature=1.0,
            budget=budget,
            is_eval=False,
        )

        reward_groups = [[item[1] for item in grp] for grp in grouped if grp]
        adv_batch = compute_batch_advantages(reward_groups, normalize_by_std=False)

        flat_segs = []
        flat_raw_advs = []
        flat_lens = []
        for grp, grp_advs in zip([g for g in grouped if g], adv_batch.advantages, strict=True):
            for (seg, _, _, _, _, _), adv in zip(grp, grp_advs, strict=True):
                if seg.trainable_token_count > 0:
                    flat_segs.append(seg)
                    flat_raw_advs.append(adv)
                    flat_lens.append(seg.trainable_token_count)

        scaled_advs = scale_advantages_for_length(
            flat_raw_advs, flat_lens, mode="constant", max_tokens=args.max_tokens
        )
        datums = [segment_to_datum(seg, advantage=a) for seg, a in zip(flat_segs, scaled_advs, strict=True)]

        ref_lps = await compute_ref_logprobs(ref_client, datums)
        for d in datums:
            budget.record_ref(total_tokens=d.model_input.length)

        sampling_lps = [d.loss_fn_inputs["logprobs"].tolist() for d in datums]
        kl_metrics = compute_kl_metrics(datums, sampling_lps, ref_lps)
        penalized_datums = apply_k1_kl_penalty(datums, sampling_lps, ref_lps, beta=args.kl_beta)
        prepared_datums = [prepare_datum_for_loss(d, "cispo") for d in penalized_datums]

        fwd_fut = training_client.forward_backward(
            prepared_datums,
            loss_fn="cispo",
            loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2},
        )
        opt_fut = training_client.optim_step(
            adam_params=tinker.AdamParams(learning_rate=args.lr, grad_clip_norm=1.0)
        )
        fwd_res = await fwd_fut
        _ = await opt_fut

        for d in prepared_datums:
            budget.record_train(total_tokens=d.model_input.length)

        train_lps = extract_training_logprobs(fwd_res)
        is_metrics = compute_is_metrics(
            penalized_datums, train_lps, loss_fn="cispo", clip_low=0.2, clip_high=0.2
        )

        steps_done = step + 1
        save_res = await training_client.save_weights_for_sampler(
            name=f"{args.run_name}-step-{steps_done:04d}",
            ttl_seconds=86_400,
        )
        cur_client = await sc.create_sampling_client(model_path=save_res.path)

        flat_items = [item for grp in grouped for item in grp]
        t1_unk = sum(1 for x in flat_items if x[3]) / max(1, len(flat_items))
        ent_proxy = sum(x[5] for x in flat_items) / max(1, sum(x[4] for x in flat_items))

        val_metrics: dict[str, float] = {}
        if steps_done % 2 == 0 or steps_done == args.steps or t1_unk <= 0.05:
            val_metrics = await _eval_val_turn1(steps_done)
            if (
                val_metrics["val_turn1/t1_unk"] <= 0.02
                and val_metrics["val_turn1/tool_valid_repl"] >= 0.94
                and val_metrics["val_turn1/chat_clean"] >= 0.75
            ):
                clean_streak += 1
            else:
                clean_streak = 0

        step_metrics: dict[str, float | int] = {
            **adv_batch.metrics,
            **kl_metrics,
            **is_metrics,
            **budget.metrics(),
            **val_metrics,
            "agent/turn1_unknown_tool_rate": t1_unk,
            "policy/entropy_proxy": ent_proxy,
            "perf/step_wall_seconds": time.monotonic() - t0,
        }
        instruments.log_metrics(step, step_metrics)
        print(
            f"[t1 step {steps_done:02d}/{args.steps:02d}] R={adv_batch.metrics['reward/mean']:.3f} "
            f"info={adv_batch.metrics['batch/frac_informative_groups']:.1%} "
            f"t1_unk={t1_unk:.1%} k1={kl_metrics['kl/k1_mean']:.4f} ent={ent_proxy:.3f} "
            f"clip={is_metrics['is_ratio/clip_frac']:.2%} hist={dict(counts)} "
            f"cost=${budget.total_cost_usd:.2f}/${args.max_dollars:.0f}",
            flush=True,
        )

        budget.check_budget()
        if clean_streak >= 2:
            print(f"[early-stop] Turn-1 clean target met for 2 consecutive val checks at step {steps_done}!", flush=True)
            break

    # Save durable Tinker checkpoint for HF/vLLM LoRA export
    ckpt_name = f"{args.run_name}-ckpt-final-step{steps_done:02d}"
    ckpt_res = await training_client.save_state(name=ckpt_name)
    print(f"[ckpt] Saved durable Turn-1-cleaned state: {ckpt_res.path}", flush=True)

    dev_eval_metrics: dict[str, float] = {}
    if args.run_dev_eval:
        print("\nRunning full 100-episode multi-turn held-out Dev Eval on Modal...", flush=True)
        eval_tasks = _build_full_dev_eval_panel()
        sandbox_pool = ModalSandboxPool(
            ModalSandboxPoolConfig(
                pool_size=10,
                cpu=2.0,
                memory_mb=4096,
                sandbox_timeout_s=3600,
                max_sandbox_age_s=2100.0,
                idle_timeout_s=600,
                block_network=True,
            )
        )
        await sandbox_pool.start()
        try:
            dev_eval_metrics = await run_dev_eval(
                step=steps_done,
                eval_tasks=eval_tasks,
                samples_per_task=4,
                policy=TinkerSamplingBackend(
                    cur_client, model_name="thinkingmachines/Inkling-2-Mini:peft:262144"
                ),
                sandbox_pool=sandbox_pool,
                rollout_cfg=RolloutConfig(
                    max_turns=36,
                    max_tokens_per_turn=16384,
                    temperature=1.0,
                    inline_cap_chars=20_000,
                    cell_timeout_s=60.0,
                    max_sub_calls_per_episode=32,
                    subagent_max_turns=6,
                    subagent_max_tokens_per_turn=4096,
                    subagent_temperature=0.7,
                    auto_fold_threshold_tokens=106_000,
                    max_folds_per_episode=4,
                    apply_reward_shaping=True,
                ),
                episode_concurrency=16,
                budget=budget,
            )
        finally:
            await sandbox_pool.close()

        instruments.log_eval_metrics(steps_done, dev_eval_metrics)
        print(
            f"[FINAL MULTI-TURN DEV EVAL] pass@1={dev_eval_metrics.get('eval/pass@1', 0):.2%} "
            f"pass@4={dev_eval_metrics.get('eval/pass@4', 0):.2%} "
            f"t1_unk={dev_eval_metrics.get('eval/agent/turn1_unknown_tool_rate', 0):.2%} "
            f"errs={dev_eval_metrics.get('eval/agent/tool_error_rate', 0):.2%} "
            f"scope_viol={dev_eval_metrics.get('eval/scope/violation_rate', 0):.2%}",
            flush=True,
        )

    summary = {
        "run_name": args.run_name,
        "resume_state": args.resume_state,
        "steps_completed": steps_done,
        "durable_checkpoint": ckpt_res.path,
        "total_cost_usd": budget.total_cost_usd,
        "dev_eval_metrics": dev_eval_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    asyncio.run(main())
