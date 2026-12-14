"""Mandatory Unit Test #2 — Live 5-Turn TITO Assert (plus Live Context-Folding TITO Check).

Runs a REAL 5-turn episode against `thinkingmachines/Inkling-2-Mini` on Tinker
(attention-only LoRA `train_attn=True, train_mlp=False, train_unembed=False`, step-0
weights, zero optimizer step) with:
- Persistent `python_repl` execution across turns
- `await bash(...)`
- Real isolated sub-agent delegation (`await rlm.spawn(...)` + `await rlm.collect(...)`)

Then runs a pure `training_client.forward` on the exact TITO `Datum`s and asserts:
    (target_logprobs - sampling_logprobs).abs().mean() < 5e-3
proving zero silent retokenization drift across turn boundaries and across context folds!
"""

from __future__ import annotations

import pytest
import tinker
import torch

from inkling_prime_rl.is_metrics import extract_training_logprobs
from inkling_prime_rl.rollout import (
    RolloutConfig,
    TaskSpec,
    TinkerSamplingBackend,
    VerificationResult,
    run_episode,
)
from inkling_prime_rl.sandbox_pool import LocalSandboxPool
from inkling_prime_rl.tito import prepare_datum_for_loss, segment_to_datum
from tests.helpers import load_tinker_api_key


def _require_tinker_key() -> str:
    key = load_tinker_api_key()
    if not key:
        pytest.skip("TINKER_API_KEY not set")
    return key


async def _await_if_future(obj):
    if hasattr(obj, "result_async"):
        return await obj.result_async()
    return obj


@pytest.mark.asyncio
async def test_5turn_tito_assert_live_inkling2() -> None:
    """Real 5-turn Inkling-2-Mini episode (REPL + sub-agent) with mean |target_lp - sample_lp| < 5e-3."""
    _require_tinker_key()

    sc = tinker.ServiceClient()
    training_client = await sc.create_lora_training_client(
        base_model="thinkingmachines/Inkling-2-Mini",
        rank=32,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
    )
    save_res = await training_client.save_weights_for_sampler(
        name="tito-5turn-verify-step0",
        ttl_seconds=3600,
    )
    sampling_client = await sc.create_sampling_client(model_path=save_res.path)
    policy = TinkerSamplingBackend(sampling_client, model_name="thinkingmachines/Inkling-2-Mini")

    prompt = (
        "Follow these 5 steps STRICTLY ONE python_repl tool call per turn (do NOT combine steps "
        "into one tool call; wait for each tool output before moving to the next step):\n"
        "Turn 1: Call python_repl to read `numbers.txt`, parse the comma-separated integers into "
        "a variable `nums`, and print `len(nums)`.\n"
        "Turn 2: Call python_repl to run `res = await bash('cat notes.txt')` and print `res.output`.\n"
        "Turn 3: Call python_repl to spawn ONE subagent with "
        "`h = await rlm.spawn('Read factor.txt using python_repl and return only the integer.', name='factor_child')` "
        "and wait for it with `out = await rlm.collect([h], timeout_ms=60000)` and print `out[0].answer_text`.\n"
        "Turn 4: Call python_repl to multiply `sum(nums)` by the integer from `factor_child`, "
        "write the integer product to `answer.txt`, and print the product.\n"
        "Turn 5: Do NOT call any tool. Reply with the final verified integer product."
    )

    async def verifier(session, final_answer: str, scope_events) -> VerificationResult:
        del scope_events
        try:
            ans_file = (await session.read_workspace_file("answer.txt")).strip()
        except Exception:
            ans_file = ""
        ok = ("120" in final_answer) or ("120" in ans_file)
        return VerificationResult(
            reward=1.0 if ok else 0.0,
            passed=ok,
            detail=f"answer.txt={ans_file!r}, final={final_answer[:80]!r}",
        )

    task = TaskSpec(
        task_id="tito_5turn_live",
        prompt=prompt,
        workspace_files={
            "numbers.txt": "5,10,15\n",
            "notes.txt": "Multiplier is stored in factor.txt\n",
            "factor.txt": "4\n",
        },
        verifier=verifier,
    )

    pool = LocalSandboxPool(pool_size=2)
    await pool.start()
    try:
        ep = await run_episode(
            task,
            policy=policy,
            sandbox_pool=pool,
            config=RolloutConfig(
                max_turns=8,
                max_tokens_per_turn=1024,
                temperature=0.2,
                subagent_max_turns=4,
                subagent_max_tokens_per_turn=512,
                auto_fold_threshold_tokens=100_000,
                effort=0.2,
            ),
        )
    finally:
        await pool.close()

    assert ep.metrics.turns >= 5, (
        f"Expected >= 5 real turns for 5-Turn TITO Assert, got {ep.metrics.turns} "
        f"(tool_calls={ep.metrics.tool_calls}, sub_calls={ep.metrics.sub_calls})"
    )
    assert ep.metrics.sub_calls >= 1, (
        f"Expected >= 1 sub-agent delegation call, got {ep.metrics.sub_calls}"
    )
    assert len(ep.segments) == 1

    datum = segment_to_datum(ep.segments[0], advantage=1.0)
    prepared = prepare_datum_for_loss(datum, "importance_sampling")

    fwd_res = await training_client.forward([prepared], loss_fn="importance_sampling")
    target_lps_all = extract_training_logprobs(fwd_res)[0]

    sampling_lps_all = datum.loss_fn_inputs["logprobs"].tolist()
    mask_all = datum.loss_fn_inputs["mask"].tolist()

    unmasked_target = torch.tensor(
        [lp for lp, m in zip(target_lps_all, mask_all, strict=True) if m > 0.0],
        dtype=torch.float32,
    )
    unmasked_sampling = torch.tensor(
        [lp for lp, m in zip(sampling_lps_all, mask_all, strict=True) if m > 0.0],
        dtype=torch.float32,
    )
    assert len(unmasked_target) > 0

    abs_diff = (unmasked_target - unmasked_sampling).abs()
    mean_abs_diff = float(abs_diff.mean().item())
    max_abs_diff = float(abs_diff.max().item())
    print(
        f"\n[5-TURN TITO ASSERT] turns={ep.metrics.turns} tool_calls={ep.metrics.tool_calls} "
        f"sub_calls={ep.metrics.sub_calls} passed={ep.passed} "
        f"unmasked_tokens={len(unmasked_target)} "
        f"mean_abs_lp_diff={mean_abs_diff:.6f} max_abs_lp_diff={max_abs_diff:.6f}"
    )
    assert mean_abs_diff < 5e-3, (
        f"5-Turn TITO Assert FAILED: mean |target_lp - sampling_lp| = {mean_abs_diff:.6f} >= 5e-3 "
        f"(max={max_abs_diff:.6f})"
    )


@pytest.mark.asyncio
async def test_live_context_folding_tito_zero_drift() -> None:
    """Live Tinker check: pre-fold + post-fold segments BOTH satisfy mean |diff| < 5e-3."""
    _require_tinker_key()

    sc = tinker.ServiceClient()
    training_client = await sc.create_lora_training_client(
        base_model="thinkingmachines/Inkling-2-Mini",
        rank=32,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
    )
    save_res = await training_client.save_weights_for_sampler(
        name="tito-fold-verify-step0",
        ttl_seconds=3600,
    )
    sampling_client = await sc.create_sampling_client(model_path=save_res.path)
    policy = TinkerSamplingBackend(sampling_client, model_name="thinkingmachines/Inkling-2-Mini")

    prompt = (
        "Follow these 3 steps ONE python_repl call per turn:\n"
        "Turn 1: Call python_repl to set `base_val = 41` and call `await compact.run('Keep base_val')`, then print `base_val`.\n"
        "Turn 2: After compaction, call python_repl to compute `ans = base_val + 1` and print `ans`.\n"
        "Turn 3: Reply with the final integer (no tool call)."
    )

    async def verifier(session, final_answer: str, scope_events) -> VerificationResult:
        del session, scope_events
        ok = "42" in final_answer
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok)

    pool = LocalSandboxPool(pool_size=1)
    await pool.start()
    try:
        ep = await run_episode(
            TaskSpec(task_id="tito_fold_live", prompt=prompt, verifier=verifier),
            policy=policy,
            sandbox_pool=pool,
            config=RolloutConfig(
                max_turns=6,
                max_tokens_per_turn=512,
                temperature=0.2,
                auto_fold_threshold_tokens=100_000,
                effort=0.2,
            ),
        )
    finally:
        await pool.close()

    assert ep.metrics.context_folds >= 1, "Expected mid-episode compaction to fire"
    assert len(ep.segments) >= 2, f"Expected pre-fold + post-fold segments, got {len(ep.segments)}"

    datums = [segment_to_datum(seg, advantage=1.0) for seg in ep.segments]
    prepared = [prepare_datum_for_loss(d, "importance_sampling") for d in datums]

    fwd_res = await training_client.forward(prepared, loss_fn="importance_sampling")
    target_lps_list = extract_training_logprobs(fwd_res)

    for idx, (datum, target_lps_all) in enumerate(zip(datums, target_lps_list, strict=True)):
        sampling_lps_all = datum.loss_fn_inputs["logprobs"].tolist()
        mask_all = datum.loss_fn_inputs["mask"].tolist()
        t_lp = torch.tensor([lp for lp, m in zip(target_lps_all, mask_all, strict=True) if m > 0.0])
        s_lp = torch.tensor([lp for lp, m in zip(sampling_lps_all, mask_all, strict=True) if m > 0.0])
        mean_diff = float((t_lp - s_lp).abs().mean().item())
        print(
            f"[FOLD SEGMENT {idx}] folded_from_summary={ep.segments[idx].folded_from_summary} "
            f"unmasked_tokens={len(t_lp)} mean_abs_lp_diff={mean_diff:.6f}"
        )
        assert mean_diff < 5e-3, f"Segment {idx} TITO drift {mean_diff:.6f} >= 5e-3"
