"""Multi-turn RLVR trainer for `thinkingmachines/Inkling-2-Mini` with Prime Agent + Modal Sandboxes.

Ports Month 1's winning recipe straight into multi-turn agentic RL:
- Attention-only LoRA (`train_attn=True, train_mlp=False, train_unembed=False`, `rank=32`)
  for clean vLLM `--enable-lora` serving on H100.
- Dr. GRPO (`normalize_by_std=False`, constant length normalization across episode Root tokens).
- CISPO (`loss_fn="cispo"`, `clip_low=0.2, clip_high=0.2`) + detached `k1` KL penalty.
- No dynamic sampling initially to protect `$/token`.
- `lag = 1..2` async rollout pipelining so long-tail agent trajectories do not stall the learner.
- Flight Instruments v2 telemetry (Month 1 + Agentic + Scope + Straggler gauges).
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tinker

from inkling_prime_rl.advantages import (
    LengthNorm,
    compute_batch_advantages,
    scale_advantages_for_length,
)
from inkling_prime_rl.budget import (
    INKLING2_MINI_256K_PRICING,
    BudgetTracker,
    Pricing,
)
from inkling_prime_rl.is_metrics import compute_is_metrics, extract_training_logprobs
from inkling_prime_rl.kl import apply_k1_kl_penalty, compute_kl_metrics, compute_ref_logprobs
from inkling_prime_rl.rollout import (
    EpisodeResult,
    PolicyBackend,
    RolloutConfig,
    TaskSpec,
    TinkerSamplingBackend,
    run_episode,
)
from inkling_prime_rl.sandbox_pool import SandboxPool
from inkling_prime_rl.telemetry import (
    FlightInstrumentsV2,
    compute_agentic_metrics,
    compute_eval_pass_metrics,
)
from inkling_prime_rl.tito import prepare_datum_for_loss, segment_to_datum


@dataclass(frozen=True)
class MultiTurnTrainConfig:
    """Configuration for multi-turn Inkling-2-Mini RLVR training (256K train / 1M sample)."""

    base_model: str = "thinkingmachines/Inkling-2-Mini:peft:262144"
    lora_rank: int = 32
    # Attention-only LoRA verified clean for vLLM --enable-lora on 1xH100
    train_attn: bool = True
    train_mlp: bool = False
    train_unembed: bool = False

    # Month 1 winning recipe: Dr. GRPO + CISPO + k1 KL (no dynamic sampling initially)
    loss_fn: str = "cispo"
    clip_low: float = 0.2
    clip_high: float = 0.2
    normalize_by_std: bool = False
    length_norm: LengthNorm = "constant"
    dr_grpo_max_tokens: int = 8192
    kl_beta: float = 0.01
    unknown_tool_turn_penalty: float = 0.0
    turn_credit_weight: float = 0.0
    resume_state: str | None = None

    # Batching & async pipelining (lag = 1..2)
    tasks_per_step: int = 8
    group_size: int = 4
    num_steps: int = 25
    rollout_lag: int = 1  # 1 or 2 steps of async rollout prefetching
    episode_concurrency: int = 16
    learning_rate: float = 2e-5
    grad_clip_norm: float = 1.0
    seed: int = 42

    # Rollout, eval, checkpointing & budget
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    eval_every: int = 25
    eval_samples_per_task: int = 4
    async_eval: bool = True
    save_every: int = 25
    max_dollars: float = 125.0
    pricing: Pricing = INKLING2_MINI_256K_PRICING
    run_dir: Path = Path("artifacts/runs/default")
    run_name: str = "inkling-prime-rl"
    wandb_project: str = "Inkling-2-Mini-prime-adapted"

    def __post_init__(self) -> None:
        if self.rollout_lag < 0 or self.rollout_lag > 2:
            raise ValueError("rollout_lag must be 0, 1, or 2")
        if self.tasks_per_step < 1 or self.group_size < 1:
            raise ValueError("tasks_per_step and group_size must be >= 1")


@dataclass
class RolloutBatch:
    """One completed step's grouped multi-turn episodes ready for the learner."""

    step: int
    policy_version: int
    grouped_episodes: list[list[EpisodeResult]]
    rollout_wall_seconds: float

    @property
    def flat_episodes(self) -> list[EpisodeResult]:
        return [ep for grp in self.grouped_episodes for ep in grp]


def build_training_datums_from_batch(
    batch: RolloutBatch,
    *,
    normalize_by_std: bool = False,
    length_norm: LengthNorm = "constant",
    dr_grpo_max_tokens: int = 4096,
    unknown_tool_turn_penalty: float = 0.0,
    turn_credit_weight: float = 0.0,
    turn_norm_std_floor: float = 0.25,
    turn_norm_clip: float = 2.0,
) -> tuple[list[tinker.Datum], dict[str, float]]:
    """Convert grouped multi-turn (and possibly multi-segment!) episodes into Tinker Datums.

    Crucial context-folding & turn-level credit guarantees:
    - Each episode's Dr. GRPO advantage is computed at the episode level and length-scaled
      using the episode's total trainable Root assistant tokens across all segments.
    - When `turn_credit_weight > 0.0` and episodes carry `ep.turn_scores` (from Turn-Level
      Agentic RULER), raw per-turn scores `c_{i,t} in [-1, 1]` are centered and normalized
      across ALL trainable Root turns in the same G-rollout group before being mixed with
      the episode advantage at the exact same length-normalization scale:
          A_{i,t} = scale_i * (A_ep_i + turn_credit_weight * norm_turn_{i,t})
    - EVERY segment (both pre-fold AND post-fold) of that episode enters the batch as its
      own `tinker.Datum` preserving exact rollout token IDs and strict Root-only masking.
    """
    reward_groups = [[ep.reward for ep in grp] for grp in batch.grouped_episodes]
    adv_batch = compute_batch_advantages(reward_groups, normalize_by_std=normalize_by_std)

    flat_episodes: list[EpisodeResult] = []
    flat_raw_advs: list[float] = []
    flat_lengths: list[int] = []
    # Map id(ep) -> normalized per-turn advantage deltas (unscaled, before length_norm)
    per_ep_norm_turn_deltas: dict[int, dict[int, float]] = {}

    tagged_turns = 0
    pos_turns = 0
    neg_turns = 0
    sign_flips = 0
    total_root_turns = 0

    for grp, grp_advs in zip(batch.grouped_episodes, adv_batch.advantages, strict=True):
        # Gather group-level per-turn scores for group-wide per-turn normalization
        grp_turn_entries: list[tuple[int, int, float]] = []  # (id(ep), turn_index, raw_c)
        has_any_nonzero_turn = False
        if turn_credit_weight > 0.0:
            for ep in grp:
                ep_turn_indices: set[int] = set()
                for seg in ep.segments:
                    for sp in seg.tagged_spans:
                        if sp.trainable:
                            ep_turn_indices.add(sp.turn_index)
                for tidx in sorted(ep_turn_indices):
                    raw_c = max(-1.0, min(1.0, float(ep.turn_scores.get(tidx, 0.0))))
                    if abs(raw_c) > 1e-6:
                        has_any_nonzero_turn = True
                        tagged_turns += 1
                        if raw_c > 0.0:
                            pos_turns += 1
                        else:
                            neg_turns += 1
                    grp_turn_entries.append((id(ep), tidx, raw_c))
                    total_root_turns += 1

        if turn_credit_weight > 0.0 and has_any_nonzero_turn and grp_turn_entries:
            vals = [c for _, _, c in grp_turn_entries]
            mean_c = sum(vals) / len(vals)
            var_c = sum((c - mean_c) ** 2 for c in vals) / len(vals)
            denom = max(var_c**0.5, float(turn_norm_std_floor))
            clip_lim = abs(float(turn_norm_clip))
            for ep_key, tidx, raw_c in grp_turn_entries:
                z = (raw_c - mean_c) / denom
                z = max(-clip_lim, min(clip_lim, z))
                per_ep_norm_turn_deltas.setdefault(ep_key, {})[tidx] = z

        for ep, adv in zip(grp, grp_advs, strict=True):
            total_trainable = sum(seg.trainable_token_count for seg in ep.segments)
            if total_trainable <= 0:
                continue
            flat_episodes.append(ep)
            flat_raw_advs.append(adv)
            flat_lengths.append(total_trainable)

    if not flat_episodes:
        return [], adv_batch.metrics

    scaled_advs = scale_advantages_for_length(
        flat_raw_advs,
        flat_lengths,
        mode=length_norm,
        max_tokens=dr_grpo_max_tokens,
    )

    datums: list[tinker.Datum] = []
    penalized_unk_turns = 0
    for ep, raw_adv, ep_adv, total_len in zip(
        flat_episodes, flat_raw_advs, scaled_advs, flat_lengths, strict=True
    ):
        # Compute exact length-norm scale factor for per-turn deltas so episode & turn terms match
        if length_norm == "constant":
            len_scale = 1.0 / float(max(1, dr_grpo_max_tokens))
        elif length_norm == "per_token":
            len_scale = 1.0 / float(max(1, total_len))
        else:
            len_scale = 1.0

        ep_turn_advs: dict[int, float] | None = None
        norm_deltas = per_ep_norm_turn_deltas.get(id(ep))
        if turn_credit_weight > 0.0 and norm_deltas:
            ep_turn_advs = {}
            for tidx, z in norm_deltas.items():
                combined_unscaled = raw_adv + turn_credit_weight * z
                if (raw_adv > 1e-9 and combined_unscaled < -1e-9) or (
                    raw_adv < -1e-9 and combined_unscaled > 1e-9
                ):
                    sign_flips += 1
                ep_turn_advs[tidx] = combined_unscaled * len_scale

        for seg in ep.segments:
            if not seg.has_trainable_tokens:
                continue
            if unknown_tool_turn_penalty > 0.0 and seg.unknown_tool_turn_indices:
                penalized_unk_turns += len(seg.unknown_tool_turn_indices)
            datums.append(
                segment_to_datum(
                    seg,
                    advantage=ep_adv,
                    unknown_tool_turn_penalty=unknown_tool_turn_penalty,
                    turn_advantages=ep_turn_advs,
                )
            )

    metrics = {
        **adv_batch.metrics,
        "batch/num_episodes": float(len(flat_episodes)),
        "batch/num_datums": float(len(datums)),
        "batch/segments_per_ep": len(datums) / len(flat_episodes),
        "batch/penalized_unknown_tool_turns": float(penalized_unk_turns),
    }
    if turn_credit_weight > 0.0:
        metrics.update(
            {
                "turn_credit/total_root_turns": float(total_root_turns),
                "turn_credit/tagged_turns": float(tagged_turns),
                "turn_credit/tagged_frac": tagged_turns / max(1, total_root_turns),
                "turn_credit/pos_turns": float(pos_turns),
                "turn_credit/neg_turns": float(neg_turns),
                "turn_credit/sign_flips": float(sign_flips),
                "turn_credit/sign_flip_frac": sign_flips / max(1, total_root_turns),
            }
        )
    return datums, metrics


async def collect_rollout_batch(
    *,
    step: int,
    tasks: Sequence[TaskSpec],
    group_size: int,
    policy: PolicyBackend,
    policy_version: int,
    sandbox_pool: SandboxPool,
    rollout_cfg: RolloutConfig,
    episode_concurrency: int,
    episode_timeout_s: float = 600.0,
) -> RolloutBatch:
    """Collect `len(tasks) * group_size` multi-turn episodes concurrently with timeout resilience."""
    from inkling_prime_rl.rollout import EpisodeMetrics

    t0 = time.monotonic()
    sem = asyncio.Semaphore(max(1, episode_concurrency))

    async def _run_one(task: TaskSpec) -> EpisodeResult:
        async with sem:
            ep_t0 = time.monotonic()
            try:
                return await asyncio.wait_for(
                    run_episode(
                        task,
                        policy=policy,
                        sandbox_pool=sandbox_pool,
                        config=rollout_cfg,
                        policy_version=policy_version,
                    ),
                    timeout=episode_timeout_s,
                )
            except Exception as exc:
                dur = time.monotonic() - ep_t0
                print(
                    f"  [rollout ERR step={step}] {task.pool_name}:{task.task_id[:36]} "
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
                    policy_version=policy_version,
                    pool_name=task.pool_name,
                )

    flat_coros = [_run_one(task) for task in tasks for _ in range(group_size)]
    flat_results = list(await asyncio.gather(*flat_coros))

    grouped: list[list[EpisodeResult]] = []
    idx = 0
    for _ in tasks:
        grouped.append(flat_results[idx : idx + group_size])
        idx += group_size

    return RolloutBatch(
        step=step,
        policy_version=policy_version,
        grouped_episodes=grouped,
        rollout_wall_seconds=time.monotonic() - t0,
    )


class AsyncLagRolloutPipeline:
    """Producer-consumer rollout pipeline implementing `lag = 0, 1, or 2` async prefetching.

    With `rollout_lag = L` (1 or 2), up to `L` future rollout batches execute in the background
    using the latest published `SamplingClient` snapshot while the learner processes the
    current batch, hiding long-tail multi-turn stragglers from the learner critical path.
    """

    def __init__(
        self,
        *,
        task_pool: Sequence[TaskSpec],
        tasks_per_step: int,
        group_size: int,
        sandbox_pool: SandboxPool,
        rollout_cfg: RolloutConfig,
        episode_concurrency: int,
        rollout_lag: int,
        seed: int = 42,
        stratified_quotas: dict[str, int] | None = None,
    ) -> None:
        if not task_pool:
            raise ValueError("task_pool must be non-empty")
        self.task_pool = list(task_pool)
        self.tasks_per_step = tasks_per_step
        self.group_size = group_size
        self.sandbox_pool = sandbox_pool
        self.rollout_cfg = rollout_cfg
        self.episode_concurrency = episode_concurrency
        self.rollout_lag = rollout_lag
        self._rng = random.Random(seed)
        self._in_flight: dict[int, asyncio.Task[RolloutBatch]] = {}
        self._stratified_quotas = dict(stratified_quotas) if stratified_quotas else None
        self._buckets: dict[str, list[TaskSpec]] = {}
        if self._stratified_quotas:
            for task in self.task_pool:
                bucket = self._bucket_key(task.pool_name, self._stratified_quotas)
                self._buckets.setdefault(bucket, []).append(task)

    @staticmethod
    def _bucket_key(pool_name: str, quotas: dict[str, int] | None = None) -> str:
        if quotas and pool_name in quotas:
            return pool_name
        if pool_name.startswith("rlm_") and pool_name != "rlm_scope":
            return "rlm"
        if pool_name == "rlm_scope":
            return "scope"
        return pool_name

    def _sample_tasks_for_step(self) -> list[TaskSpec]:
        if self._stratified_quotas:
            chosen: list[TaskSpec] = []
            for bucket, quota in self._stratified_quotas.items():
                candidates = self._buckets.get(bucket) or []
                if not candidates or quota <= 0:
                    continue
                if len(candidates) >= quota:
                    chosen.extend(self._rng.sample(candidates, quota))
                else:
                    chosen.extend(self._rng.choice(candidates) for _ in range(quota))
            if chosen:
                self._rng.shuffle(chosen)
                return chosen
        if len(self.task_pool) >= self.tasks_per_step:
            return self._rng.sample(self.task_pool, self.tasks_per_step)
        return [self._rng.choice(self.task_pool) for _ in range(self.tasks_per_step)]

    def launch_step(self, step: int, *, policy: PolicyBackend, policy_version: int) -> None:
        if step in self._in_flight:
            return
        tasks = self._sample_tasks_for_step()
        self._in_flight[step] = asyncio.create_task(
            collect_rollout_batch(
                step=step,
                tasks=tasks,
                group_size=self.group_size,
                policy=policy,
                policy_version=policy_version,
                sandbox_pool=self.sandbox_pool,
                rollout_cfg=self.rollout_cfg,
                episode_concurrency=self.episode_concurrency,
            )
        )

    async def await_step(self, step: int) -> RolloutBatch:
        task = self._in_flight.pop(step)
        return await task

    async def cancel_all(self) -> None:
        tasks = list(self._in_flight.values())
        self._in_flight.clear()
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def run_dev_eval(
    *,
    step: int,
    eval_tasks: Sequence[TaskSpec],
    samples_per_task: int,
    policy: PolicyBackend,
    sandbox_pool: SandboxPool,
    rollout_cfg: RolloutConfig,
    episode_concurrency: int,
    budget: BudgetTracker,
) -> dict[str, float]:
    """Run Dev evaluation and return `eval/pass@1`, `eval/pass@8`, and agentic eval gauges."""
    eval_batch = await collect_rollout_batch(
        step=step,
        tasks=eval_tasks,
        group_size=samples_per_task,
        policy=policy,
        policy_version=step,
        sandbox_pool=sandbox_pool,
        rollout_cfg=rollout_cfg,
        episode_concurrency=episode_concurrency,
    )
    for ep in eval_batch.flat_episodes:
        budget.record_eval(
            prompt_tokens=ep.metrics.uncached_prefill_tokens,
            cached_prompt_tokens=ep.metrics.cached_prefill_tokens,
            completion_tokens=(
                ep.metrics.total_root_assistant_tokens + ep.metrics.total_subagent_sample_tokens
            ),
        )

    grouped_passes = [[ep.passed for ep in grp] for grp in eval_batch.grouped_episodes]
    ks = [k for k in (1, 4, 8) if samples_per_task >= k]
    pass_metrics = compute_eval_pass_metrics(grouped_passes, ks=ks)
    agent_metrics = compute_agentic_metrics(eval_batch.flat_episodes)

    # Also break down pass@1 by task pool (termgrade / scale800 / cyber / rlm_scope)
    by_pool: dict[str, list[list[bool]]] = {}
    for grp in eval_batch.grouped_episodes:
        pname = grp[0].pool_name if grp else "default"
        by_pool.setdefault(pname, []).append([ep.passed for ep in grp])
    pool_metrics: dict[str, float] = {}
    for pname, pgroups in by_pool.items():
        pm = compute_eval_pass_metrics(pgroups, ks=(1,))
        if "eval/pass@1" in pm:
            pool_metrics[f"eval/pool/{pname}/pass@1"] = pm["eval/pass@1"]

    return {
        **pass_metrics,
        **pool_metrics,
        **{f"eval/{k}": v for k, v in agent_metrics.items()},
    }


async def run_training_loop(
    *,
    config: MultiTurnTrainConfig,
    train_tasks: Sequence[TaskSpec],
    eval_tasks: Sequence[TaskSpec] | None,
    sandbox_pool: SandboxPool,
    instruments: FlightInstrumentsV2,
    service_client: Any | None = None,
    stratified_quotas: dict[str, int] | None = None,
    group_scorer: Any | None = None,
) -> dict[str, Any]:
    """Run the full multi-turn Inkling-2-Mini RLVR training loop with async lag pipelining."""
    sc = service_client or tinker.ServiceClient()
    if config.resume_state:
        print(
            f"[resume] Warm-starting LoRA weights from durable state: {config.resume_state}",
            flush=True,
        )
        training_client = await sc.create_training_client_from_state(path=config.resume_state)
    else:
        training_client = await sc.create_lora_training_client(
            base_model=config.base_model,
            rank=config.lora_rank,
            train_attn=config.train_attn,
            train_mlp=config.train_mlp,
            train_unembed=config.train_unembed,
        )

    # Snapshot step-0 frozen reference client for k1 KL penalty & initial policy v0
    init_sampler_res = await training_client.save_weights_for_sampler(
        name=f"{config.run_name}-step-0000",
        ttl_seconds=86_400,
    )
    ref_sampling_client = await sc.create_sampling_client(model_path=init_sampler_res.path)
    current_sampling_client = ref_sampling_client
    current_policy_version = 0

    budget = BudgetTracker(max_dollars=config.max_dollars, pricing=config.pricing)
    await sandbox_pool.start()

    pipeline = AsyncLagRolloutPipeline(
        task_pool=train_tasks,
        tasks_per_step=config.tasks_per_step,
        group_size=config.group_size,
        sandbox_pool=sandbox_pool,
        rollout_cfg=config.rollout,
        episode_concurrency=config.episode_concurrency,
        rollout_lag=config.rollout_lag,
        seed=config.seed,
        stratified_quotas=stratified_quotas,
    )

    last_metrics: dict[str, float | int] = {}
    bg_eval_tasks: list[asyncio.Task[None]] = []
    saved_checkpoints: list[dict[str, Any]] = []
    try:
        # Prime the async pipeline with `1 + rollout_lag` initial rollout steps
        initial_prefetch = min(config.num_steps, 1 + config.rollout_lag)
        for s in range(initial_prefetch):
            pipeline.launch_step(
                s,
                policy=TinkerSamplingBackend(current_sampling_client, model_name=config.base_model),
                policy_version=current_policy_version,
            )

        for step in range(config.num_steps):
            budget.begin_step()
            step_t0 = time.monotonic()

            batch = await pipeline.await_step(step)
            actual_lag = step - batch.policy_version

            # Token accounting for rollouts (separating cached vs uncached TITO prefill)
            for ep in batch.flat_episodes:
                budget.record_rollout(
                    prompt_tokens=ep.metrics.uncached_prefill_tokens,
                    cached_prompt_tokens=ep.metrics.cached_prefill_tokens,
                    completion_tokens=(
                        ep.metrics.total_root_assistant_tokens
                        + ep.metrics.total_subagent_sample_tokens
                    ),
                )

            ruler_metrics: dict[str, float] = {}
            if group_scorer is not None:
                ruler_metrics = await group_scorer.score_batch(
                    batch.grouped_episodes, step=step
                )

            datums, adv_metrics = build_training_datums_from_batch(
                batch,
                normalize_by_std=config.normalize_by_std,
                length_norm=config.length_norm,
                dr_grpo_max_tokens=config.dr_grpo_max_tokens,
                unknown_tool_turn_penalty=config.unknown_tool_turn_penalty,
                turn_credit_weight=config.turn_credit_weight,
            )
            agent_metrics = compute_agentic_metrics(batch.flat_episodes)

            kl_metrics: dict[str, float] = {}
            is_metrics: dict[str, float] = {}

            if datums:
                # Reference logprobs + detached k1 KL penalty
                ref_lps = await compute_ref_logprobs(ref_sampling_client, datums)
                for d in datums:
                    budget.record_ref(total_tokens=d.model_input.length)

                sampling_lps = [d.loss_fn_inputs["logprobs"].tolist() for d in datums]
                kl_metrics = compute_kl_metrics(datums, sampling_lps, ref_lps)
                penalized_datums = apply_k1_kl_penalty(
                    datums, sampling_lps, ref_lps, beta=config.kl_beta
                )
                prepared_datums = [
                    prepare_datum_for_loss(d, config.loss_fn) for d in penalized_datums
                ]

                loss_fn_config: dict[str, float | str] | None = None
                if config.loss_fn in ("cispo", "ppo", "gspo"):
                    loss_fn_config = {
                        "clip_low_threshold": 1.0 - config.clip_low,
                        "clip_high_threshold": 1.0 + config.clip_high,
                    }

                fwd_bwd_fut = training_client.forward_backward(
                    prepared_datums,
                    loss_fn=config.loss_fn,
                    loss_fn_config=loss_fn_config,
                )
                optim_fut = training_client.optim_step(
                    adam_params=tinker.AdamParams(
                        learning_rate=config.learning_rate,
                        grad_clip_norm=config.grad_clip_norm,
                    )
                )
                fwd_bwd_res = await fwd_bwd_fut
                _ = await optim_fut

                for d in prepared_datums:
                    budget.record_train(total_tokens=d.model_input.length)

                train_lps = extract_training_logprobs(fwd_bwd_res)
                is_metrics = compute_is_metrics(
                    penalized_datums,
                    train_lps,
                    loss_fn=config.loss_fn,
                    clip_low=config.clip_low,
                    clip_high=config.clip_high,
                )

                # Publish updated sampler weights for upcoming pipelined batches
                next_version = step + 1
                save_res = await training_client.save_weights_for_sampler(
                    name=f"{config.run_name}-step-{next_version:04d}",
                    ttl_seconds=86_400,
                )
                current_sampling_client = await sc.create_sampling_client(model_path=save_res.path)
                current_policy_version = next_version

                # Durable milestone checkpoint for HF/vLLM LoRA export
                if config.save_every > 0 and (
                    next_version % config.save_every == 0 or next_version == config.num_steps
                ):
                    ckpt_name = f"{config.run_name}-ckpt-{next_version:04d}"
                    ckpt_res = await training_client.save_state(name=ckpt_name)
                    saved_checkpoints.append(
                        {"step": next_version, "name": ckpt_name, "path": ckpt_res.path}
                    )
                    print(f"[ckpt] Saved durable state step={next_version}: {ckpt_res.path}", flush=True)

            # Launch the next future step at `step + 1 + rollout_lag`
            next_launch = step + 1 + config.rollout_lag
            if next_launch < config.num_steps:
                pipeline.launch_step(
                    next_launch,
                    policy=TinkerSamplingBackend(
                        current_sampling_client, model_name=config.base_model
                    ),
                    policy_version=current_policy_version,
                )

            raw_pass_rate = sum(1 for ep in batch.flat_episodes if ep.passed) / max(
                1, len(batch.flat_episodes)
            )
            step_metrics: dict[str, float | int] = {
                **adv_metrics,
                **agent_metrics,
                **ruler_metrics,
                **kl_metrics,
                **is_metrics,
                **budget.metrics(),
                "reward/pass_rate": raw_pass_rate,
                "pipeline/policy_lag": actual_lag,
                "perf/rollout_wall_seconds": batch.rollout_wall_seconds,
                "perf/step_wall_seconds": time.monotonic() - step_t0,
            }
            instruments.log_metrics(step, step_metrics)
            last_metrics = step_metrics
            ruler_str = (
                f" ruler_ok={ruler_metrics.get('ruler/judge_parse_ok_rate', 0):.0%}"
                f" r_std={ruler_metrics.get('ruler/score_std_mean', 0):.2f}"
                f" j_s={ruler_metrics.get('ruler/judge_wall_seconds', 0):.0f}s"
                + (
                    f" flips={int(adv_metrics.get('turn_credit/sign_flips', 0))}"
                    if config.turn_credit_weight > 0.0
                    else ""
                )
                if ruler_metrics
                else ""
            )
            print(
                f"[step {step + 1:03d}/{config.num_steps:03d}] "
                f"pass={raw_pass_rate:.2%} R={step_metrics.get('reward/mean', 0):.3f} "
                f"info={step_metrics.get('batch/frac_informative_groups', 0):.2%} "
                f"errs={step_metrics.get('agent/tool_error_rate', 0):.2%} "
                f"t1_unk={step_metrics.get('agent/turn1_unknown_tool_rate', 0):.1%} "
                f"subs={step_metrics.get('agent/sub_calls_per_ep', 0):.2f} "
                f"spw={step_metrics.get('rlm/spawn_many_rate', 0):.0%} "
                f"et={step_metrics.get('rlm/end_turn_rate', 0):.0%} "
                f"slp={step_metrics.get('rlm/sleep_poll_rate', 0):.0%} "
                f"turns_p50={step_metrics.get('agent/turns_p50', 0):.1f} "
                f"k1={step_metrics.get('kl/k1_mean', 0):.4f} "
                f"clip={step_metrics.get('is_ratio/clip_frac', 0):.2%}"
                f"{ruler_str} "
                f"lag={actual_lag} cost=${budget.total_cost_usd:.2f}/${config.max_dollars:.0f}",
                flush=True,
            )

            # Periodic Dev eval (async in background when config.async_eval=True)
            if (
                eval_tasks
                and config.eval_every > 0
                and ((step + 1) % config.eval_every == 0 or (step + 1) == config.num_steps)
            ):
                eval_step = step + 1
                eval_policy = TinkerSamplingBackend(
                    current_sampling_client, model_name=config.base_model
                )

                async def _do_eval(es: int = eval_step, ep_pol: PolicyBackend = eval_policy) -> None:
                    try:
                        em = await run_dev_eval(
                            step=es,
                            eval_tasks=eval_tasks,
                            samples_per_task=config.eval_samples_per_task,
                            policy=ep_pol,
                            sandbox_pool=sandbox_pool,
                            rollout_cfg=config.rollout,
                            episode_concurrency=max(4, config.episode_concurrency // 2),
                            budget=budget,
                        )
                        instruments.log_eval_metrics(es, em)
                        print(
                            f"[eval step={es:03d}] pass@1={em.get('eval/pass@1', 0):.2%} "
                            f"pass@4={em.get('eval/pass@4', 0):.2%} "
                            f"errs={em.get('eval/agent/tool_error_rate', 0):.2%} "
                            f"t1_unk={em.get('eval/agent/turn1_unknown_tool_rate', 0):.1%} "
                            f"subs={em.get('eval/agent/sub_calls_per_ep', 0):.2f} "
                            f"spw={em.get('eval/rlm/spawn_many_rate', 0):.0%} "
                            f"et={em.get('eval/rlm/end_turn_rate', 0):.0%} "
                            f"slp={em.get('eval/rlm/sleep_poll_rate', 0):.0%} "
                            f"attr={em.get('eval/rlm/attr_error_rate', 0):.0%}",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[eval ERR step={es:03d}] {type(exc).__name__}: {exc}", flush=True)

                if config.async_eval:
                    bg_eval_tasks.append(asyncio.create_task(_do_eval()))
                else:
                    await _do_eval()

            budget.check_budget()

        if bg_eval_tasks:
            await asyncio.gather(*bg_eval_tasks, return_exceptions=True)
    finally:
        await pipeline.cancel_all()
        for t in bg_eval_tasks:
            if not t.done():
                t.cancel()
        await sandbox_pool.close()

    return {
        "steps_completed": config.num_steps,
        "last_metrics": last_metrics,
        "saved_checkpoints": saved_checkpoints,
        "total_cost_usd": budget.total_cost_usd,
    }
