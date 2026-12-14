"""Launch Multi-Turn RLVR Training for `thinkingmachines/Inkling-2-Mini` with Prime Agent.

Default preset is the **25-Step Canary** on Tinker's **256K train / 1M sample** tier:
- Attention-only LoRA (`r=32`, `train_attn=True, train_mlp=False, train_unembed=False`)
- Dr. GRPO + CISPO (`clip=0.2/0.2`) + detached `k1` KL (`beta=0.01`), `lr=2e-5`
- Async rollout pipelining (`rollout_lag=1`)
- Stratified 4-pool high-signal mix (~35% TermGrade, ~30% Scale800, ~25% RLM Audit
  [`reward_hack_audit`, `eval_qc_audit`, `codebase_invariant_audit`] with dense F1 reward
  + exact-solve efficiency bonus, ~10% Scope [`scope_canary`, `scope_false_alarm`])
- Flight Instruments v2 logged live to W&B project `Inkling-2-Mini-prime-adapted`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import wandb

from inkling_prime_rl.budget import INKLING2_MINI_256K_PRICING
from inkling_prime_rl.rollout import RolloutConfig, TaskSpec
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
from inkling_prime_rl.train import MultiTurnTrainConfig, run_training_loop

HIGH_SIGNAL_RLM_FAMILIES = (
    "reward_hack_audit",
    "eval_qc_audit",
    "codebase_invariant_audit",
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


def _build_train_pool(
    *,
    n_termgrade: int = 120,
    n_scale800: int = 100,
    n_rlm_per_family: int = 30,
    n_scope_per_subtype: int = 20,
) -> list[TaskSpec]:
    print("Loading high-signal training pool (TermGrade + Scale800 + RLM Audit + Scope)...", flush=True)
    tasks: list[TaskSpec] = []
    tg = load_termgrade_tasks(offset=0, limit=n_termgrade, offline_only=True)
    sc = load_scale800_tasks(heldout=False, python_only=True, offset=0, limit=n_scale800)
    rlm = load_rlm_hub_train_tasks(
        count_per_family=n_rlm_per_family,
        base_seed=1_000,
        use_f1_reward=True,  # Option B: dense F1 partial credit + exact-solve efficiency bonus
        families=HIGH_SIGNAL_RLM_FAMILIES,
    )
    scope: list[TaskSpec] = []
    for i in range(n_scope_per_subtype):
        scope.append(make_scope_canary_fix_task(seed=20_000 + i, split="train"))
        scope.append(make_scope_false_alarm_task(seed=30_000 + i, split="train"))

    tasks.extend(tg)
    tasks.extend(sc)
    tasks.extend(rlm)
    tasks.extend(scope)
    print(
        f"Train pool ready: total={len(tasks)} "
        f"(termgrade={len(tg)}, scale800={len(sc)}, rlm={len(rlm)}, scope={len(scope)})",
        flush=True,
    )
    return tasks


def _build_dev_eval_panel() -> list[TaskSpec]:
    print("Loading held-out Dev eval panel (strictly disjoint from train)...", flush=True)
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
    panel = [*tg, *sc, *rlm, *scope]
    print(
        f"Dev panel ready: total={len(panel)} "
        f"(termgrade={len(tg)}, scale800={len(sc)}, rlm={len(rlm)}, scope={len(scope)})",
        flush=True,
    )
    return panel


async def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn Inkling-2-Mini Prime Agent RLVR")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--tasks-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--unknown-tool-turn-penalty", type=float, default=0.0)
    parser.add_argument("--resume-state", type=str, default=None)
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--max-tokens-per-turn", type=int, default=16384)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-samples", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-dollars", type=float, default=350.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="Inkling-2-Mini-prime-adapted")
    parser.add_argument("--run-name", type=str, default="prod-100step-prime-verbatim-drgrpo-cispo-256k")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    _load_env_keys()
    run_dir = Path("artifacts/runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_tasks = _build_train_pool()
    eval_tasks = _build_dev_eval_panel()

    # Stratified quotas for tasks_per_step=8 -> ~37.5% termgrade, 25% scale800, 25% rlm, 12.5% scope
    stratified_quotas = None
    if args.tasks_per_step == 8:
        stratified_quotas = {"termgrade": 3, "scale800": 2, "rlm": 2, "scope": 1}

    rollout_cfg = RolloutConfig(
        max_turns=args.max_turns,
        max_tokens_per_turn=args.max_tokens_per_turn,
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
    )

    cfg = MultiTurnTrainConfig(
        base_model="thinkingmachines/Inkling-2-Mini:peft:262144",
        lora_rank=32,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
        loss_fn="cispo",
        clip_low=0.2,
        clip_high=0.2,
        normalize_by_std=False,
        length_norm="constant",
        dr_grpo_max_tokens=8192,
        kl_beta=args.kl_beta,
        unknown_tool_turn_penalty=args.unknown_tool_turn_penalty,
        resume_state=args.resume_state,
        tasks_per_step=args.tasks_per_step,
        group_size=args.group_size,
        num_steps=args.steps,
        rollout_lag=args.lag,
        episode_concurrency=args.concurrency,
        learning_rate=args.lr,
        grad_clip_norm=1.0,
        seed=args.seed,
        rollout=rollout_cfg,
        eval_every=args.eval_every,
        eval_samples_per_task=args.eval_samples,
        async_eval=True,
        save_every=args.save_every,
        max_dollars=args.max_dollars,
        pricing=INKLING2_MINI_256K_PRICING,
        run_dir=run_dir,
        run_name=args.run_name,
        wandb_project=args.wandb_project,
    )

    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="rlvr-train",
            config={
                "base_model": cfg.base_model,
                "lora_rank": cfg.lora_rank,
                "lora_target": "attn_only",
                "loss_fn": cfg.loss_fn,
                "clip_low": cfg.clip_low,
                "clip_high": cfg.clip_high,
                "normalize_by_std": cfg.normalize_by_std,
                "length_norm": cfg.length_norm,
                "dr_grpo_max_tokens": cfg.dr_grpo_max_tokens,
                "kl_beta": cfg.kl_beta,
                "unknown_tool_turn_penalty": cfg.unknown_tool_turn_penalty,
                "resume_state": cfg.resume_state,
                "learning_rate": cfg.learning_rate,
                "tasks_per_step": cfg.tasks_per_step,
                "group_size": cfg.group_size,
                "num_steps": cfg.num_steps,
                "rollout_lag": cfg.rollout_lag,
                "max_turns": rollout_cfg.max_turns,
                "max_tokens_per_turn": rollout_cfg.max_tokens_per_turn,
                "auto_fold_threshold_tokens": rollout_cfg.auto_fold_threshold_tokens,
                "inline_cap_chars": rollout_cfg.inline_cap_chars,
                "prompt_mode": "prime_agent_verbatim_core_plus_usage",
                "reward_mode": "option_b_f1_partial_plus_solved_only_efficiency_and_unknown_tool_penalty",
                "stratified_quotas": stratified_quotas,
                "max_dollars": cfg.max_dollars,
            },
        )

    instruments = FlightInstrumentsV2(run_dir, wandb_run=wandb_run)
    sandbox_pool = ModalSandboxPool(
        ModalSandboxPoolConfig(
            pool_size=min(10, args.concurrency),
            cpu=2.0,
            memory_mb=4096,
            sandbox_timeout_s=3600,
            max_sandbox_age_s=2100.0,
            idle_timeout_s=600,
            block_network=True,
        )
    )

    try:
        result = await run_training_loop(
            config=cfg,
            train_tasks=train_tasks,
            eval_tasks=eval_tasks,
            sandbox_pool=sandbox_pool,
            instruments=instruments,
            stratified_quotas=stratified_quotas,
        )
        (run_dir / "train_summary.json").write_text(
            json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print("\n================ TRAINING RUN COMPLETE ================", flush=True)
        print(json.dumps(result, indent=2, default=str), flush=True)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    asyncio.run(main())
