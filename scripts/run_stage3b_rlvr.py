"""Launch Stage 3b Online Multi-Turn RLVR (`inkling-prime-v2`, RLM Edition).

Warm-starts directly from the Stage 3a Context-Distilled SFT checkpoint
(`stage3a-rlm-sft-lr15e5-ckpt`, where unseen-domain `spawn_many` + `end_turn` already
sit at 100% and `sleep_poll`/`attr_error` sit at 0%) and optimizes end-to-end semantic
accuracy, depth-1 worker reliability, routing precision, and coding retention with:

- Attention-only LoRA (`r=32`, `train_attn=True, train_mlp=False, train_unembed=False`)
  for clean vLLM `--enable-lora` serving on 1xH100
- Dr. GRPO (`normalize_by_std=False`, constant length norm `8192`) + CISPO (`0.2 / 0.28`)
  + detached `k1` KL (`beta=0.005`, anchored to the Stage 3a SFT warm-start weights)
- Exact 7-bucket stratified quotas (`tasks_per_step=8 x group_size=4 = 32 eps/step`):
    - 1x `rlm_mapreduce_linear` (O(N) semantic map-reduce, 4 train domains)
    - 1x `rlm_mapreduce_pairs` (O(N^2) pairwise F1, 4 train domains)
    - 1x `rlm_multihop_research` (3-hop document corpus synthesis, 4 train domains)
    - 2x `rlm_depth1_worker` (standalone Depth-1 subagent worker training, `allow_spawn=False`)
    - 1x `rlm_routing_inline` (negative control: symbolic CSV tasks, penalizes over-spawning)
    - 1x `termgrade` (Harbor terminal coding retention)
    - 1x `scale800` (Harbor SWE coding retention)
- Strictly disjoint held-out Dev eval panel (unseen `supply_chain_dispatches` domain +
  held-out `termgrade` + `scale800`) logged live to W&B `Inkling-2-Mini-prime-adapted`.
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
from inkling_prime_rl.tasks.rlm_elicitation import (
    build_rlm_elicitation_dev_pool,
    build_rlm_elicitation_train_pool,
)
from inkling_prime_rl.telemetry import FlightInstrumentsV2
from inkling_prime_rl.train import MultiTurnTrainConfig, run_training_loop

DEFAULT_STAGE3A_CKPT = (
    "tinker://15c41a04-93d3-5b7a-944f-224c6dcdb408:train:0/weights/stage3a-rlm-sft-lr15e5-ckpt"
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


def _build_train_pool() -> list[TaskSpec]:
    print("Loading Stage 3b train pool (RLM Elicitation + Depth-1 Worker + Coding Retention)...", flush=True)
    rlm_tasks = build_rlm_elicitation_train_pool(
        n_linear=32,
        n_pairs=24,
        n_research=24,
        n_depth1_worker=32,
        n_inline_routing=16,
        base_seed=20_000,  # Distinct seeds from Stage 3a SFT (which used base_seed=10_000)
    )
    tg = load_termgrade_tasks(offset=0, limit=120, offline_only=True)
    sc = load_scale800_tasks(heldout=False, python_only=True, offset=0, limit=100)
    tasks = [*rlm_tasks, *tg, *sc]
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.pool_name] = counts.get(t.pool_name, 0) + 1
    print(f"Train pool ready: total={len(tasks)} breakdown={counts}", flush=True)
    return tasks


def _build_dev_eval_panel() -> list[TaskSpec]:
    print("Loading Stage 3b held-out Dev panel (unseen supply_chain_dispatches + held-out coding)...", flush=True)
    rlm_dev = build_rlm_elicitation_dev_pool(
        n_linear=2,
        n_pairs=2,
        n_research=2,
        n_depth1_worker=3,
        n_inline_routing=2,
        base_seed=90_000,
    )
    tg = load_termgrade_tasks(offset=880, limit=3, offline_only=True)
    all_held_sc = load_scale800_tasks(heldout=True, python_only=True, limit=None)
    sc = random.Random(2026).sample(all_held_sc, min(3, len(all_held_sc)))
    panel = [*rlm_dev, *tg, *sc]
    counts: dict[str, int] = {}
    for t in panel:
        counts[t.pool_name] = counts.get(t.pool_name, 0) + 1
    print(f"Dev panel ready: total={len(panel)} breakdown={counts}", flush=True)
    return panel


async def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3b Online RLVR (Inkling-Prime v2 RLM Edition)")
    parser.add_argument("--resume-state", type=str, default=DEFAULT_STAGE3A_CKPT)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--tasks-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.005)
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--max-turns", type=int, default=28)
    parser.add_argument("--max-tokens-per-turn", type=int, default=16384)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-dollars", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="Inkling-2-Mini-prime-adapted")
    parser.add_argument("--run-name", type=str, default="stage3b-50step-rlm-elicitation-v2")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    _load_env_keys()
    run_dir = Path("artifacts/runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_tasks = _build_train_pool()
    eval_tasks = _build_dev_eval_panel()

    stratified_quotas = None
    if args.tasks_per_step == 8:
        stratified_quotas = {
            "rlm_mapreduce_linear": 1,
            "rlm_mapreduce_pairs": 1,
            "rlm_multihop_research": 1,
            "rlm_depth1_worker": 2,
            "rlm_routing_inline": 1,
            "termgrade": 1,
            "scale800": 1,
        }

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
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        normalize_by_std=False,
        length_norm="constant",
        dr_grpo_max_tokens=8192,
        kl_beta=args.kl_beta,
        unknown_tool_turn_penalty=0.0,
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
            job_type="rlvr-stage3b",
            config={
                "stage": "stage3b_rlm_elicitation_v2",
                "base_model": cfg.base_model,
                "resume_state": cfg.resume_state,
                "lora_rank": cfg.lora_rank,
                "lora_target": "attn_only",
                "loss_fn": cfg.loss_fn,
                "clip_low": cfg.clip_low,
                "clip_high": cfg.clip_high,
                "normalize_by_std": cfg.normalize_by_std,
                "length_norm": cfg.length_norm,
                "dr_grpo_max_tokens": cfg.dr_grpo_max_tokens,
                "kl_beta": cfg.kl_beta,
                "learning_rate": cfg.learning_rate,
                "tasks_per_step": cfg.tasks_per_step,
                "group_size": cfg.group_size,
                "num_steps": cfg.num_steps,
                "rollout_lag": cfg.rollout_lag,
                "max_turns": rollout_cfg.max_turns,
                "max_tokens_per_turn": rollout_cfg.max_tokens_per_turn,
                "auto_fold_threshold_tokens": rollout_cfg.auto_fold_threshold_tokens,
                "inline_cap_chars": rollout_cfg.inline_cap_chars,
                "prompt_mode": "prime_agent_v0.10.7_verbatim_depth0_and_depth1",
                "reward_mode": "verifiable_outcome_plus_rlm_fluency_shaping",
                "stratified_quotas": stratified_quotas,
                "max_dollars": cfg.max_dollars,
            },
        )

    instruments = FlightInstrumentsV2(run_dir, wandb_run=wandb_run)
    sandbox_pool = ModalSandboxPool(
        ModalSandboxPoolConfig(
            pool_size=min(args.pool_size, args.concurrency),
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
        print("\n================ STAGE 3B RLVR COMPLETE ================", flush=True)
        print(json.dumps(result, indent=2, default=str), flush=True)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    asyncio.run(main())
