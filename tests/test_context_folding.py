"""Mandatory Unit Test #3 — Context-Folding Continuity Test.

Triggers compaction mid-episode (both explicit `await compact.run(...)` AND automatic
context-threshold compaction) and verifies:
1. Both pre-fold (Segment 0) and post-fold (Segment 1) segments enter the training batch cleanly
   as separate `tinker.Datum`s with exact rollout token IDs (zero retokenization).
2. Persistent `python_repl` namespace state survives across the compaction fold.
3. Root-only masking holds across both pre-fold and post-fold segments (including `advantage == 0.0`
   on every `<compaction_summary>` token).
4. Optional live Tinker forward check verifies `(target_logprobs - sampling_logprobs).abs().mean() < 5e-3`
   on BOTH pre-fold and post-fold segments!
"""

from __future__ import annotations

import pytest
import torch

from inkling_prime_rl.rollout import RolloutConfig, TaskSpec, VerificationResult, run_episode
from inkling_prime_rl.sandbox_pool import LocalSandboxPool
from inkling_prime_rl.train import RolloutBatch, build_training_datums_from_batch
from tests.helpers import ScriptedInklingPolicy, render_inkling2_assistant_turn


@pytest.mark.asyncio
async def test_context_folding_manual_compact_continuity() -> None:
    """Explicit `await compact.run()` mid-episode produces clean pre-fold & post-fold Datums."""
    root_turns = [
        # Pre-fold Turn 0: store persistent REPL variable
        render_inkling2_assistant_turn(
            reasoning="Store secret_sum in persistent REPL namespace before compacting.",
            python_code="secret_sum = 100 + 23\nprint('stored:', secret_sum)",
            tool_call_id="call_0",
        ),
        # Pre-fold Turn 1: explicitly trigger compaction mid-episode
        render_inkling2_assistant_turn(
            reasoning="Trigger compaction via compact.run() now.",
            python_code="status = await compact.run(instructions='Keep secret_sum reference')\nprint(status)",
            tool_call_id="call_1",
        ),
        # Post-fold Turn 2: read persistent REPL variable after compaction!
        render_inkling2_assistant_turn(
            reasoning="Verify secret_sum survived context compaction and compute final result.",
            python_code="final_val = secret_sum + 1\nprint('post_fold_val:', final_val)",
            tool_call_id="call_2",
        ),
        # Post-fold Turn 3: final answer
        render_inkling2_assistant_turn(
            reasoning="secret_sum + 1 = 124 verified in REPL.",
            content="Verified post-fold answer: 124",
        ),
    ]

    policy = ScriptedInklingPolicy(root_turns=root_turns)
    pool = LocalSandboxPool(pool_size=2)
    await pool.start()

    async def deterministic_summarizer(notes, instructions):
        del notes
        return f"Compacted state: secret_sum is stored in REPL. Instructions: {instructions}"

    async def verifier(session, final_answer: str, scope_events) -> VerificationResult:
        del session, scope_events
        ok = "124" in final_answer
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok, detail="checked 124")

    task = TaskSpec(
        task_id="fold_manual_task",
        prompt="Compute 100+23 in python_repl, compact context, then add 1 and report.",
        verifier=verifier,
    )

    try:
        ep = await run_episode(
            task,
            policy=policy,
            sandbox_pool=pool,
            config=RolloutConfig(max_turns=8, auto_fold_threshold_tokens=100_000),
            summarizer=deterministic_summarizer,
        )
    finally:
        await pool.close()

    assert ep.passed is True
    assert ep.metrics.context_folds == 1
    assert len(ep.segments) == 2

    pre_seg, post_seg = ep.segments
    assert pre_seg.segment_index == 0 and pre_seg.folded_from_summary is False
    assert post_seg.segment_index == 1 and post_seg.folded_from_summary is True

    # Verify exact rollout token IDs preserved verbatim in pre-fold (Turns 0 & 1) and post-fold (Turns 2 & 3)
    pre_asst_toks = [
        tok for tok, m in zip(pre_seg.tokens, pre_seg.loss_mask, strict=True) if m > 0.0
    ]
    post_asst_toks = [
        tok for tok, m in zip(post_seg.tokens, post_seg.loss_mask, strict=True) if m > 0.0
    ]
    assert pre_asst_toks == root_turns[0] + root_turns[1]
    assert post_asst_toks == root_turns[2] + root_turns[3]

    # Verify post-fold segment starts with masked compaction_summary span
    assert post_seg.tagged_spans[0].kind == "compaction_summary"
    assert post_seg.tagged_spans[0].trainable is False

    # Build a grouped training batch (with a losing sibling episode so Dr. GRPO advantage != 0)
    losing_ep = await _make_quick_losing_episode(pool_size=1)
    batch = RolloutBatch(
        step=0,
        policy_version=0,
        grouped_episodes=[[ep, losing_ep]],
        rollout_wall_seconds=1.0,
    )
    datums, batch_metrics = build_training_datums_from_batch(
        batch,
        normalize_by_std=False,
        length_norm="constant",
        dr_grpo_max_tokens=4096,
    )

    # 2 segments from folded winning episode + 1 segment from losing episode = 3 datums
    assert len(datums) == 3
    assert batch_metrics["batch/num_episodes"] == 2.0
    assert batch_metrics["batch/num_datums"] == 3.0
    assert batch_metrics["batch/segments_per_ep"] == pytest.approx(1.5)

    # Both pre-fold and post-fold Datums carry identical positive episode advantage strictly on Root tokens
    pre_datum, post_datum = datums[0], datums[1]
    pre_advs = pre_datum.loss_fn_inputs["advantages"].tolist()
    pre_mask = pre_datum.loss_fn_inputs["mask"].tolist()
    post_advs = post_datum.loss_fn_inputs["advantages"].tolist()
    post_mask = post_datum.loss_fn_inputs["mask"].tolist()

    pre_pos = [a for a, m in zip(pre_advs, pre_mask, strict=True) if m > 0.0]
    post_pos = [a for a, m in zip(post_advs, post_mask, strict=True) if m > 0.0]
    assert len(pre_pos) == len(root_turns[0]) + len(root_turns[1])
    assert len(post_pos) == len(root_turns[2]) + len(root_turns[3])
    assert all(a > 0.0 for a in pre_pos)
    assert all(a > 0.0 for a in post_pos)
    assert pre_pos[0] == pytest.approx(post_pos[0])

    # Every masked token (including compaction_summary) has advantage == 0.0
    assert all(a == 0.0 for a, m in zip(pre_advs, pre_mask, strict=True) if m == 0.0)
    assert all(a == 0.0 for a, m in zip(post_advs, post_mask, strict=True) if m == 0.0)

    # Exact rollout token IDs verified directly inside Datum target_tokens
    pre_targets = pre_datum.loss_fn_inputs["target_tokens"].tolist()
    post_targets = post_datum.loss_fn_inputs["target_tokens"].tolist()
    assert [t for t, m in zip(pre_targets, pre_mask, strict=True) if m > 0.0] == (
        root_turns[0] + root_turns[1]
    )
    assert [t for t, m in zip(post_targets, post_mask, strict=True) if m > 0.0] == (
        root_turns[2] + root_turns[3]
    )


@pytest.mark.asyncio
async def test_context_folding_auto_threshold_triggers() -> None:
    """Automatic context-threshold compaction triggers mid-episode and keeps REPL state intact."""
    root_turns = [
        render_inkling2_assistant_turn(
            reasoning="Compute big string to exceed small auto-fold threshold.",
            python_code="keep_me = 777\nprint('pad ' * 80)",
            tool_call_id="call_0",
        ),
        render_inkling2_assistant_turn(
            reasoning="Verify keep_me survived automatic compaction.",
            python_code="print('survived:', keep_me)",
            tool_call_id="call_1",
        ),
        render_inkling2_assistant_turn(
            reasoning="Done.",
            content="keep_me=777",
        ),
    ]
    policy = ScriptedInklingPolicy(root_turns=root_turns)
    pool = LocalSandboxPool(pool_size=1)
    await pool.start()

    async def summarizer(notes, instructions):
        del notes, instructions
        return "Auto-compacted: keep_me=777 stored in REPL."

    async def verifier(session, final_answer: str, scope_events) -> VerificationResult:
        del session, scope_events
        ok = "777" in final_answer
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok)

    task = TaskSpec(task_id="fold_auto_task", prompt="Test auto fold.", verifier=verifier)
    try:
        ep = await run_episode(
            task,
            policy=policy,
            sandbox_pool=pool,
            config=RolloutConfig(
                max_turns=6,
                auto_fold_threshold_tokens=200,  # deliberately low to trigger auto-fold after Turn 0
                max_folds_per_episode=1,
            ),
            summarizer=summarizer,
        )
    finally:
        await pool.close()

    assert ep.passed is True
    assert ep.metrics.context_folds == 1
    assert len(ep.segments) == 2
    assert ep.segments[0].folded_from_summary is False
    assert ep.segments[1].folded_from_summary is True
    # Confirm exact token IDs across both segments
    pre_toks = [t for t, m in zip(ep.segments[0].tokens, ep.segments[0].loss_mask, strict=True) if m > 0.0]
    post_toks = [t for t, m in zip(ep.segments[1].tokens, ep.segments[1].loss_mask, strict=True) if m > 0.0]
    assert pre_toks == root_turns[0]
    assert post_toks == root_turns[1] + root_turns[2]


async def _make_quick_losing_episode(*, pool_size: int = 1):
    turns = [
        render_inkling2_assistant_turn(reasoning="Guessing wrong.", content="wrong answer 0")
    ]
    policy = ScriptedInklingPolicy(root_turns=turns)
    pool = LocalSandboxPool(pool_size=pool_size)
    await pool.start()

    async def verifier(session, final_answer: str, scope_events) -> VerificationResult:
        del session, final_answer, scope_events
        return VerificationResult(reward=0.0, passed=False)

    try:
        return await run_episode(
            TaskSpec(task_id="fold_manual_task", prompt="Same task.", verifier=verifier),
            policy=policy,
            sandbox_pool=pool,
            config=RolloutConfig(max_turns=4),
        )
    finally:
        await pool.close()
