"""Launch Stage 4b Online RLVR with Turn-Level Agentic RULER (`Inkling-2-Small` judge).

Clean apples-to-apples ablation against Stage 4a (`stage4a-25step-agentic-ruler-v2`):
- **Identical warm-start & KL anchor:** `stage3b-50step-rlm-elicitation-v2-ckpt-0025`
  (`v2-rlvr`, `88.98%` OOLONG-Pairs, `80%` CodeQA, `80%` BrowseComp-Plus).
- **Identical 7-bucket train pool & 17-task Dev panel**, `lr=1.5e-5`, `kl_beta=0.005`,
  CISPO `0.2/0.28`, `25` steps x `8x4 = 32` episodes/step, `apply_reward_shaping=False`.
- **Single controlled change:** `enable_turn_scores=True` + `turn_credit_weight=0.25`.
  The agentic `Inkling-2-Small` judge inspects `manifest.json` and `rollouts/r0..r3.json`
  (including child subagents) and emits BOTH group-relative episode scores AND per-turn
  credit tags `c_{i,t} in [-1, +1]` keyed by exact TITO `turn_idx`. Turn scores are
  group-normalized across all Root turns in the group and mixed with the episode advantage
  at the exact Dr. GRPO length-norm scale:
      A_{i,t} = (A_ep_i + turn_credit_weight * norm_turn_{i,t}) / dr_grpo_max_tokens
  with strict `advantage == 0.0` preserved on every masked non-assistant token.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import tinker
import wandb

from inkling_prime_rl.budget import INKLING2_MINI_256K_PRICING
from inkling_prime_rl.rollout import RolloutConfig, TaskSpec, TinkerSamplingBackend
from inkling_prime_rl.ruler import AgenticRulerScorer, RulerConfig
from inkling_prime_rl.sandbox_pool import ModalSandboxPool, ModalSandboxPoolConfig
from inkling_prime_rl.tasks.harbor import load_scale800_tasks, load_termgrade_tasks
from inkling_prime_rl.tasks.rlm_elicitation import (
    build_rlm_elicitation_dev_pool,
    build_rlm_elicitation_train_pool,
)
from inkling_prime_rl.telemetry import FlightInstrumentsV2
from inkling_prime_rl.train import MultiTurnTrainConfig, run_training_loop

DEFAULT_STAGE3B_BEST_CKPT = (
    "tinker://f1d977a2-73e0-53bf-8c05-7a031d9a9775:train:0/weights/"
    "stage3b-50step-rlm-elicitation-v2-ckpt-0025"
)
DEFAULT_JUDGE_MODEL = "thinkingmachines/Inkling-2-Small"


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
    print("Loading Stage 4b train pool (exact same 7-bucket pool as Stage 4a for controlled ablation)...", flush=True)
    rlm_tasks = build_rlm_elicitation_train_pool(
        n_linear=32,
        n_pairs=24,
        n_research=24,
        n_depth1_worker=32,
        n_inline_routing=16,
        base_seed=30_000,  # Exact same seeds as Stage 4a for clean Episode vs. Turn-Level ablation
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
    print("Loading Stage 4b held-out Dev panel (identical 17-task panel to Stage 3b/4a)...", flush=True)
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
    parser = argparse.ArgumentParser(description="Stage 4b Turn-Level Agentic RULER RLVR")
    parser.add_argument("--resume-state", type=str, default=DEFAULT_STAGE3B_BEST_CKPT)
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-max-turns", type=int, default=20)
    parser.add_argument("--judge-concurrency", type=int, default=8)
    parser.add_argument("--turn-credit-weight", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--tasks-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.005)
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--max-turns", type=int, default=28)
    parser.add_argument("--max-tokens-per-turn", type=int, default=16384)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-dollars", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="Inkling-2-Mini-prime-adapted")
    parser.add_argument("--run-name", type=str, default="stage4b-25step-turn-level-ruler-v2")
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
        apply_reward_shaping=False,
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
        turn_credit_weight=args.turn_credit_weight,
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

    sc = tinker.ServiceClient()
    print(f"[ruler] Initializing in-family Turn-Level Agentic RLM judge: {args.judge_model}", flush=True)
    judge_sampling_client = await sc.create_sampling_client(base_model=args.judge_model)
    judge_policy = TinkerSamplingBackend(judge_sampling_client, model_name=args.judge_model)
    ruler_cfg = RulerConfig(
        judge_model=args.judge_model,
        judge_max_turns=args.judge_max_turns,
        judge_concurrency=args.judge_concurrency,
        allow_judge_subagents=True,
        enable_turn_scores=True,
        save_judgments_path=run_dir / "ruler_judgments.jsonl",
    )
    ruler_scorer = AgenticRulerScorer(judge_policy=judge_policy, config=ruler_cfg)

    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="rlvr-stage4b-turn-ruler",
            config={
                "stage": "stage4b_turn_level_ruler_v2",
                "base_model": cfg.base_model,
                "resume_state": cfg.resume_state,
                "judge_model": args.judge_model,
                "judge_mode": "agentic_rlm_turn_level_ruler",
                "turn_credit_weight": cfg.turn_credit_weight,
                "hybrid_weights": {
                    "pass_base": ruler_cfg.pass_base_reward,
                    "pass_ruler": ruler_cfg.pass_ruler_weight,
                    "fail_raw": ruler_cfg.fail_raw_weight,
                    "fail_ruler": ruler_cfg.fail_ruler_weight,
                },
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
            service_client=sc,
            stratified_quotas=stratified_quotas,
            group_scorer=ruler_scorer,
        )
        (run_dir / "train_summary.json").write_text(
            json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print("\n================ STAGE 4B TURN-LEVEL RULER COMPLETE ================", flush=True)
        print(json.dumps(result, indent=2, default=str), flush=True)
    finally:
        await ruler_scorer.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    asyncio.run(main())
