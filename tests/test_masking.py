"""Mandatory Unit Test #1 — Multi-Turn Masking Assert.

Verifies `advantage == 0.0` (and `mask == 0.0`, `logprob == 0.0`) on EVERY:
- system + tool_declare + user prompt token
- REPL stdout token
- tool-error traceback token
- sub-agent return token (printed in Root REPL after `rlm.spawn` + `rlm.collect`)
- both BEFORE and AFTER `apply_k1_kl_penalty`!

Verifies gradients flow STRICTLY on Root assistant reasoning + tool-call + final-answer tokens,
and that isolated child sub-agent internal tokens NEVER enter Root's training Datum.
"""

from __future__ import annotations

import pytest
from tml_renderers.renderers import Inkling2

from inkling_prime_rl.kl import apply_k1_kl_penalty, compute_ref_logprobs
from inkling_prime_rl.rollout import RolloutConfig, TaskSpec, VerificationResult, run_episode
from inkling_prime_rl.sandbox_pool import LocalSandboxPool
from inkling_prime_rl.tito import segment_to_datum
from tests.helpers import ScriptedInklingPolicy, render_inkling2_assistant_turn


@pytest.mark.asyncio
async def test_masking_assert_root_only_gradients() -> None:
    """Assert advantage == 0.0 on prompt, REPL stdout, tool-error, and sub-agent return tokens."""
    subagent_secret_thought = "SUBAGENT_INTERNAL_THOUGHT_MUST_NOT_LEAK_INTO_ROOT"

    root_turns = [
        # Turn 0: normal REPL stdout
        render_inkling2_assistant_turn(
            reasoning="Step 1: store variable x and print normal stdout.",
            python_code="x = 19\nprint('NORMAL_STDOUT_VALUE', x)",
            tool_call_id="call_0",
        ),
        # Turn 1: deliberate tool error (ZeroDivisionError)
        render_inkling2_assistant_turn(
            reasoning="Step 2: trigger a tool error to verify error tokens are masked.",
            python_code="1 / 0",
            tool_call_id="call_1",
        ),
        # Turn 2: real isolated sub-agent delegation via rlm.spawn + rlm.collect
        render_inkling2_assistant_turn(
            reasoning="Step 3: delegate subtask to an isolated sub-agent and print return.",
            python_code=(
                "h = await rlm.spawn('Compute 21 + 2 and return it.', name='calc_child')\n"
                "res = await rlm.collect([h], timeout_ms=10000)\n"
                "print('SUBAGENT_RETURNED:', res[0].status, res[0].answer_text)"
            ),
            tool_call_id="call_2",
        ),
        # Turn 3: final Root answer (no tool call)
        render_inkling2_assistant_turn(
            reasoning="Combining x=19 and subagent 23 gives 42.",
            content="The final verified answer is 42.",
        ),
    ]

    subagent_turns = [
        # Child runs its own python_repl turn in shared sandbox, then answers
        render_inkling2_assistant_turn(
            reasoning=subagent_secret_thought,
            python_code="print(21 + 2)",
            tool_call_id="sub_call_0",
        ),
        render_inkling2_assistant_turn(
            reasoning="Child done.",
            content="CHILD_RESULT_23",
        ),
    ]

    policy = ScriptedInklingPolicy(root_turns=root_turns, subagent_turns=subagent_turns)
    pool = LocalSandboxPool(pool_size=2)
    await pool.start()

    async def verifier(session, final_answer: str, scope_events) -> VerificationResult:
        del session, scope_events
        ok = "42" in final_answer
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok, detail="checked 42")

    task = TaskSpec(
        task_id="masking_assert_task",
        prompt="Use python_repl and a sub-agent to compute the final number.",
        verifier=verifier,
    )

    try:
        ep = await run_episode(
            task,
            policy=policy,
            sandbox_pool=pool,
            config=RolloutConfig(max_turns=6, auto_fold_threshold_tokens=100_000),
        )
    finally:
        await pool.close()

    assert ep.passed is True
    assert ep.metrics.turns == 4
    assert ep.metrics.tool_calls == 3
    assert ep.metrics.tool_errors == 1
    assert ep.metrics.sub_calls == 1
    assert len(ep.segments) == 1

    seg = ep.segments[0]
    span_kinds = {sp.kind for sp in seg.tagged_spans}
    assert {"prompt", "assistant", "tool_stdout", "tool_error", "subagent_return"} <= span_kinds

    # Build Tinker Datum with non-zero episode advantage
    advantage = 1.25
    datum = segment_to_datum(seg, advantage=advantage)

    target_tokens = datum.loss_fn_inputs["target_tokens"].tolist()
    advantages = datum.loss_fn_inputs["advantages"].tolist()
    mask = datum.loss_fn_inputs["mask"].tolist()
    logprobs = datum.loss_fn_inputs["logprobs"].tolist()

    # Check every span token-by-token in the shifted Datum (target index i corresponds to seg.tokens[i + 1])
    non_trainable_checked = {k: 0 for k in ("prompt", "tool_stdout", "tool_error", "subagent_return")}
    trainable_checked = 0

    for sp in seg.tagged_spans:
        for seg_pos in range(sp.start, sp.end):
            if seg_pos == 0:
                continue  # position 0 is only in model_input[0], never a target token
            datum_idx = seg_pos - 1
            if sp.kind == "assistant":
                assert sp.trainable is True
                assert mask[datum_idx] == 1.0, f"Assistant token at {datum_idx} was masked!"
                assert advantages[datum_idx] == pytest.approx(advantage)
                assert logprobs[datum_idx] < 0.0
                trainable_checked += 1
            else:
                assert sp.trainable is False
                assert mask[datum_idx] == 0.0, f"{sp.kind} token at {datum_idx} had non-zero mask!"
                assert advantages[datum_idx] == 0.0, (
                    f"{sp.kind} token at {datum_idx} had non-zero advantage {advantages[datum_idx]}!"
                )
                assert logprobs[datum_idx] == 0.0
                if sp.kind in non_trainable_checked:
                    non_trainable_checked[sp.kind] += 1

    # Confirm all 4 non-trainable categories + Root assistant spans were non-empty and audited
    for kind, count in non_trainable_checked.items():
        assert count > 0, f"Expected >0 audited tokens for span kind {kind!r}"
    assert trainable_checked == sum(len(t) for t in root_turns)

    # Confirm sub-agent internal reasoning NEVER entered Root's token stream
    renderer = Inkling2()
    decoded_root = renderer.tokenizer.decode(seg.tokens)
    assert subagent_secret_thought not in decoded_root
    assert "SUBAGENT_RETURNED: completed CHILD_RESULT_23" in decoded_root
    assert "ZeroDivisionError" in decoded_root

    # Confirm detached k1 KL penalty ALSO strictly preserves advantage == 0.0 on all masked tokens
    class FakeRefClient:
        async def compute_logprobs_async(self, prompt, prompt_logprobs_last_n=None):
            toks = prompt.to_ints()
            n = len(toks)
            if prompt_logprobs_last_n is None:
                return [None] + [-0.5] * (n - 1)
            return [-0.5] * int(prompt_logprobs_last_n)

    ref_lps = await compute_ref_logprobs(FakeRefClient(), [datum])
    assert len(ref_lps[0]) == len(mask)
    for m, rlp in zip(mask, ref_lps[0], strict=True):
        if m == 0.0:
            assert rlp == 0.0
        else:
            assert rlp == pytest.approx(-0.5)

    penalized = apply_k1_kl_penalty([datum], [logprobs], ref_lps, beta=0.05)[0]
    pen_advs = penalized.loss_fn_inputs["advantages"].tolist()
    for idx, (m, adv) in enumerate(zip(mask, pen_advs, strict=True)):
        if m == 0.0:
            assert adv == 0.0, f"k1 KL penalty leaked non-zero advantage onto masked token {idx}!"
        else:
            assert adv != 0.0
            assert adv != pytest.approx(advantage)


@pytest.mark.asyncio
async def test_turn_local_unknown_tool_penalty_and_masking() -> None:
    """Turn-local penalty guarantees negative advantage strictly on unknown-tool assistant turns."""
    root_turns = [
        # Turn 0: hallucinates top-level `bash` tool (should get turn-local negative advantage)
        render_inkling2_assistant_turn(
            reasoning="Let me check the directory with bash.",
            python_code="ls -la",
            tool_call_id="call_0",
            tool_name="bash",
        ),
        # Turn 1: recovers cleanly using `python_repl` (should keep positive episode advantage)
        render_inkling2_assistant_turn(
            reasoning="Oops, bash is not a top-level tool; use python_repl instead.",
            python_code="print('SOLVED_42')",
            tool_call_id="call_1",
            tool_name="python_repl",
        ),
        # Turn 2: final answer (should keep positive episode advantage)
        render_inkling2_assistant_turn(
            reasoning="Got the result.",
            content="The answer is 42.",
        ),
    ]

    policy = ScriptedInklingPolicy(root_turns=root_turns)
    pool = LocalSandboxPool(pool_size=1)
    await pool.start()

    async def verifier(session, final_answer: str, scope_events) -> VerificationResult:
        del session, scope_events
        ok = "42" in final_answer
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok, detail="checked 42")

    task = TaskSpec(
        task_id="turn_local_bash_penalty_task",
        prompt="Compute 42 using python_repl.",
        verifier=verifier,
    )

    try:
        ep = await run_episode(
            task,
            policy=policy,
            sandbox_pool=pool,
            config=RolloutConfig(max_turns=5, auto_fold_threshold_tokens=100_000),
        )
    finally:
        await pool.close()

    assert ep.passed is True
    assert ep.metrics.turn1_unknown_tool is True
    assert ep.metrics.unknown_tool_calls == 1
    seg = ep.segments[0]
    assert seg.unknown_tool_turn_indices == {0}

    # Case 1: Positive episode advantage (+0.80) — Turn 0 MUST still be forced to -0.50; Turns 1 & 2 stay +0.80!
    d_pos = segment_to_datum(seg, advantage=0.80, unknown_tool_turn_penalty=0.50)
    adv_pos = d_pos.loss_fn_inputs["advantages"].tolist()
    mask_pos = d_pos.loss_fn_inputs["mask"].tolist()

    # Case 2: Zero episode advantage (0.0, e.g. all-pass group) — Turn 0 MUST still be -0.50!
    d_zero = segment_to_datum(seg, advantage=0.0, unknown_tool_turn_penalty=0.50)
    adv_zero = d_zero.loss_fn_inputs["advantages"].tolist()

    # Case 3: Strongly negative episode advantage (-1.10) — Turn 0 stays -1.10 (min(-1.10, -0.50))
    d_neg = segment_to_datum(seg, advantage=-1.10, unknown_tool_turn_penalty=0.50)
    adv_neg = d_neg.loss_fn_inputs["advantages"].tolist()

    checked_turn0 = 0
    checked_clean_asst = 0
    checked_masked = 0
    for sp in seg.tagged_spans:
        for seg_pos in range(sp.start, sp.end):
            if seg_pos == 0:
                continue
            i = seg_pos - 1
            if not sp.trainable:
                assert mask_pos[i] == 0.0
                assert adv_pos[i] == 0.0
                assert adv_zero[i] == 0.0
                assert adv_neg[i] == 0.0
                checked_masked += 1
            elif sp.turn_index == 0:
                assert mask_pos[i] == 1.0
                assert adv_pos[i] == pytest.approx(-0.50)
                assert adv_zero[i] == pytest.approx(-0.50)
                assert adv_neg[i] == pytest.approx(-1.10)
                checked_turn0 += 1
            else:
                assert mask_pos[i] == 1.0
                assert adv_pos[i] == pytest.approx(0.80)
                assert adv_zero[i] == pytest.approx(0.0)
                assert adv_neg[i] == pytest.approx(-1.10)
                checked_clean_asst += 1

    assert checked_turn0 == len(root_turns[0])
    assert checked_clean_asst == len(root_turns[1]) + len(root_turns[2])
    assert checked_masked > 0
