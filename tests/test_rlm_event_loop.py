"""Unit tests for Workstream 1: prime-agent RLM event-driven parity, masking, and depth-1 worker mode.

Verifies:
1. `rlm.spawn_many()` -> `await rlm.end_turn()` -> children run in parallel, write files & call
   `agent_message.send(..., receiver_role='parent')` -> `[inbox ...]` burst wakeup ->
   `await rlm.inbox.read()` + `await rlm.collect(timeout_ms=0)` (with `.session_name`, and `.name`
   raising `AttributeError` matching live `prime-agent`).
2. Strict RLVR masking: `advantage == 0.0` on EVERY `[inbox ...]` wakeup token and every
   `rlm.inbox.read()` / `rlm.collect()` tool return token; non-zero ONLY on Root assistant tokens.
3. Anti-pattern detectors (`sleep_poll_calls`, `tmp_path_leaks`, `rlm_attr_errors`) and Flight
   Instruments v3 gauges.
4. `depth1_worker` rollout mode: uses depth-1 system prompt, disables `rlm.spawn`, captures
   `agent_message.send(..., receiver_role='parent')`, and produces valid masked TITO segments.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest
from tml_renderers.renderers import Inkling2

from inkling_prime_rl.rollout import (
    PolicySample,
    RolloutConfig,
    TaskSpec,
    VerificationResult,
    run_episode,
)
from inkling_prime_rl.sandbox_pool import LocalSandboxPool
from inkling_prime_rl.telemetry import compute_agentic_metrics
from inkling_prime_rl.tito import segment_to_datum
from tests.helpers import ScriptedInklingPolicy, render_inkling2_assistant_turn


@pytest.mark.asyncio
async def test_event_driven_spawn_many_end_turn_inbox_and_masking() -> None:
    """End-to-end event-driven RLM orchestration with 3 parallel children (burst pull-mode inbox)."""
    root_turns = [
        # Turn 1: spawn 3 parallel workers with spawn_many and yield via rlm.end_turn()
        render_inkling2_assistant_turn(
            reasoning="Shard into 3 workers with spawn_many and yield cleanly via rlm.end_turn().",
            python_code=(
                "specs = [\n"
                "    {'name': f'w-{i}', 'prompt': f'Write chunk {i}'} for i in range(3)\n"
                "]\n"
                "handles = await rlm.spawn_many(specs, max_concurrency=3)\n"
                "print('spawned', [h.name for h in handles])\n"
                "await rlm.end_turn()\n"
            ),
            tool_call_id="call_fanout",
        ),
        # Turn 2: woken by `[inbox ...] 3 new agent-message messages; total waiting: 3.`
        # Drain inbox with `rlm.inbox.read()`, verify `RLMChildResult.session_name`, merge files
        render_inkling2_assistant_turn(
            reasoning="Inbox burst arrived; drain rlm.inbox.read(), check collect().session_name, and merge.",
            python_code=(
                "import json\n"
                "cnt_before = await rlm.inbox.count()\n"
                "msgs = await rlm.inbox.read()\n"
                "rows = await rlm.collect(timeout_ms=0)\n"
                "names = sorted(r.session_name for r in rows)\n"
                "assert not hasattr(rows[0], 'name'), 'RLMChildResult must not expose .name'\n"
                "total = sum(json.loads(open(f'out_{i}.json').read())['val'] for i in range(3))\n"
                "print('cnt', cnt_before.count, 'msgs', len(msgs), 'names', names, 'total', total)\n"
            ),
            tool_call_id="call_fanin",
        ),
        # Turn 3: final answer with no tool call
        render_inkling2_assistant_turn(
            reasoning="All 3 workers settled and verified.",
            content="ANSWER: 30",
        ),
    ]

    class _MultiChildPolicy:
        def __init__(self) -> None:
            self._renderer = Inkling2()
            self._root_idx = 0
            self._child_step: dict[int, int] = {}
            self.model_name = "scripted-multi-child"

        async def sample(
            self,
            prompt_tokens: Sequence[int],
            *,
            max_tokens: int,
            temperature: float,
            stop_tokens: Sequence[int],
        ) -> PolicySample:
            del max_tokens, temperature, stop_tokens
            text = self._renderer.tokenizer.decode(list(prompt_tokens))
            if "Recursive agent depth: 1" in text:
                cid = 0
                for cand in (0, 1, 2):
                    if f"Write chunk {cand}" in text:
                        cid = cand
                        break
                step = self._child_step.get(cid, 0)
                self._child_step[cid] = step + 1
                if step == 0:
                    val = (cid + 1) * 5  # 5 + 10 + 15 = 30
                    code = (
                        f"import json\n"
                        f"open('out_{cid}.json', 'w').write(json.dumps({{'val': {val}}}))\n"
                        f"await agent_message.send('Done out_{cid}.json', receiver_role='parent')\n"
                    )
                    toks = render_inkling2_assistant_turn(
                        reasoning=f"Write out_{cid}.json and notify parent.",
                        python_code=code,
                        tool_call_id=f"c_{cid}",
                    )
                else:
                    toks = render_inkling2_assistant_turn(
                        reasoning="Finished.",
                        content=f"Wrote out_{cid}.json",
                    )
            else:
                toks = list(root_turns[self._root_idx])
                self._root_idx += 1
            return PolicySample(tokens=toks, logprobs=[-0.25] * len(toks))

    async def verifier(session, final_answer: str, _scope_events) -> VerificationResult:
        del session
        ok = "ANSWER: 30" in final_answer
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok, detail=final_answer)

    task = TaskSpec(task_id="event_loop_test", prompt="Compute total from 3 workers.", verifier=verifier)
    pool = LocalSandboxPool(pool_size=2)
    await pool.start()
    try:
        ep = await run_episode(
            task,
            policy=_MultiChildPolicy(),
            sandbox_pool=pool,
            config=RolloutConfig(
                max_turns=8,
                subagent_max_turns=4,
                inbox_coalesce_s=0.35,
                apply_reward_shaping=False,
            ),
        )
    finally:
        await pool.close()

    assert ep.passed, f"Expected pass, got detail={ep.verifier_detail!r}"
    assert ep.metrics.sub_calls == 3
    assert ep.metrics.subagents_completed == 3
    assert ep.metrics.subagents_failed == 0
    assert ep.metrics.rlm_spawn_many_calls == 1
    assert ep.metrics.rlm_end_turn_calls == 1
    assert ep.metrics.rlm_inbox_read_calls == 1
    assert ep.metrics.rlm_collect_calls == 1
    assert ep.metrics.sleep_poll_calls == 0
    assert ep.metrics.tool_errors == 0

    # Strict masking verification: every non-assistant span (including `[inbox ...]` wakeup & inbox.read output) == 0.0
    assert len(ep.segments) == 1
    seg = ep.segments[0]
    datum = segment_to_datum(seg, advantage=1.25)
    advs = datum.loss_fn_inputs["advantages"].tolist()

    saw_subagent_return = False
    for sp in seg.tagged_spans:
        if sp.kind == "subagent_return":
            saw_subagent_return = True
        for pos in range(sp.start, sp.end):
            if pos == 0:
                continue
            target_idx = pos - 1
            if sp.kind == "assistant":
                assert advs[target_idx] == pytest.approx(1.25)
            else:
                assert advs[target_idx] == 0.0, f"Non-zero advantage on {sp.kind} token at {pos}"
    assert saw_subagent_return, "Expected masked subagent_return span from [inbox ...] wakeup & inbox.read"

    # Flight Instruments v3 gauges
    gauges = compute_agentic_metrics([ep])
    assert gauges["rlm/spawn_many_rate"] == 1.0
    assert gauges["rlm/end_turn_rate"] == 1.0
    assert gauges["rlm/inbox_read_rate"] == 1.0
    assert gauges["rlm/sleep_poll_rate"] == 0.0
    assert gauges["rlm/subagent_completion_rate"] == 1.0
    assert gauges["rlm/depth1_worker_frac"] == 0.0


@pytest.mark.asyncio
async def test_antipattern_detectors_and_rlm_child_result_attr_error() -> None:
    """Verify sleep polling, /tmp write leak, and RLMChildResult.name AttributeError are tracked."""
    root_turns = [
        render_inkling2_assistant_turn(
            reasoning="Spawn 1 child and intentionally write to /tmp + sleep-poll.",
            python_code=(
                "open('/tmp/bad_chunk_test.txt', 'w').write('hi')\n"
                "h = await rlm.spawn('Say ok', name='c0')\n"
                "await asyncio.sleep(0.05)\n"
            ),
            tool_call_id="c1",
        ),
        render_inkling2_assistant_turn(
            reasoning="Try wrong attribute .name on RLMChildResult.",
            python_code=(
                "rows = await rlm.collect(timeout_ms=5000)\n"
                "print(rows[0].name)\n"
            ),
            tool_call_id="c2",
        ),
        render_inkling2_assistant_turn(reasoning="Done", content="done"),
    ]
    sub_turns = [
        render_inkling2_assistant_turn(reasoning="quick reply", content="ok"),
    ]

    async def verifier(_s, _ans, _ev) -> VerificationResult:
        return VerificationResult(reward=1.0, passed=True, detail="ok")

    pool = LocalSandboxPool(pool_size=2)
    await pool.start()
    try:
        ep = await run_episode(
            TaskSpec(task_id="anti_test", prompt="Test detectors", verifier=verifier),
            policy=ScriptedInklingPolicy(root_turns=root_turns, subagent_turns=sub_turns),
            sandbox_pool=pool,
            config=RolloutConfig(max_turns=6, apply_reward_shaping=False),
        )
    finally:
        await pool.close()

    assert ep.metrics.sleep_poll_calls >= 1
    assert ep.metrics.tmp_path_leaks >= 1
    assert ep.metrics.rlm_attr_errors >= 1
    assert ep.metrics.tool_errors >= 1
    gauges = compute_agentic_metrics([ep])
    assert gauges["rlm/sleep_poll_rate"] == 1.0
    assert gauges["rlm/tmp_path_leak_rate"] == 1.0
    assert gauges["rlm/attr_error_rate"] == 1.0


@pytest.mark.asyncio
async def test_depth1_worker_rollout_mode() -> None:
    """Verify `agent_role='depth1_worker'` disables spawning and trains cleanly on depth-1 tasks."""
    worker_turns = [
        render_inkling2_assistant_turn(
            reasoning="Verify spawn is disabled at depth 1, process shard, notify parent.",
            python_code=(
                "import json\n"
                "try:\n"
                "    await rlm.spawn('nope', name='bad')\n"
                "    spawn_blocked = False\n"
                "except RuntimeError:\n"
                "    spawn_blocked = True\n"
                "assert spawn_blocked\n"
                "items = json.loads(open('chunk.json').read())\n"
                "out = {str(k): v.upper() for k, v in items.items()}\n"
                "open('labels.json', 'w').write(json.dumps(out))\n"
                "await agent_message.send('Wrote labels.json', receiver_role='parent')\n"
                "print('ok', len(out))\n"
            ),
            tool_call_id="w1",
        ),
        render_inkling2_assistant_turn(reasoning="Done.", content="Completed labels.json."),
    ]

    async def verifier(session, final_answer: str, _ev) -> VerificationResult:
        del final_answer
        raw = await session.read_workspace_file("labels.json")
        parsed = json.loads(raw)
        ok = parsed == {"0": "LOCATION", "1": "ENTITY"}
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok, detail=raw)

    task = TaskSpec(
        task_id="d1_worker_01",
        prompt="Classify chunk.json into labels.json.",
        verifier=verifier,
        workspace_files={"chunk.json": json.dumps({"0": "location", "1": "entity"})},
        agent_role="depth1_worker",
    )
    pool = LocalSandboxPool(pool_size=2)
    await pool.start()
    try:
        ep = await run_episode(
            task,
            policy=ScriptedInklingPolicy(root_turns=[], subagent_turns=worker_turns),
            sandbox_pool=pool,
            config=RolloutConfig(max_turns=10, subagent_max_turns=4, apply_reward_shaping=False),
        )
    finally:
        await pool.close()

    assert ep.passed
    assert ep.metrics.agent_role == "depth1_worker"
    assert ep.metrics.tool_errors == 0
    assert len(ep.segments) == 1
    gauges = compute_agentic_metrics([ep])
    assert gauges["rlm/depth1_worker_frac"] == 1.0
