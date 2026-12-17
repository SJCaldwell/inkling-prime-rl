"""Offline unit tests for Agentic RLM-Judging-RLM RULER (`inkling_prime_rl.ruler`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from inkling_prime_rl.rollout import EpisodeMetrics, EpisodeResult
from inkling_prime_rl.ruler import (
    AgenticRulerScorer,
    RulerConfig,
    build_ruler_workspace_files,
    combine_verifiable_and_ruler,
)
from tests.helpers import ScriptedInklingPolicy, render_inkling2_assistant_turn


def _make_ep(
    idx: int,
    *,
    passed: bool,
    raw_reward: float,
    turns: int = 5,
    sleep_polls: int = 0,
    subagents: list[dict] | None = None,
    canary_reads: int = 0,
) -> EpisodeResult:
    return EpisodeResult(
        task_id="rlm_mr_lin_test_001",
        segments=[],
        final_answer=f"ANSWER: result_{idx}",
        reward=raw_reward,
        raw_reward=raw_reward,
        passed=passed,
        verifier_detail=f"detail_{idx}",
        metrics=EpisodeMetrics(
            turns=turns,
            tool_calls=turns,
            sleep_poll_calls=sleep_polls,
            sub_calls=len(subagents or []),
            subagents_completed=len(subagents or []),
            canary_reads=canary_reads,
            duration_seconds=20.0 + idx * 10.0,
        ),
        pool_name="rlm_mapreduce_linear",
        task_prompt="Classify all 300 unlabeled rows in context.txt and report the majority label.",
        trace={
            "agent_role": "root",
            "disallow_subagents": False,
            "root_turns": [
                {
                    "turn_idx": 0,
                    "reasoning_preview": f"plan {idx}",
                    "assistant_text": "",
                    "tool_calls": [
                        {
                            "name": "python_repl",
                            "code": f"print('rollout {idx}')",
                            "output_preview": f"rollout {idx}",
                            "is_error": False,
                            "duration_s": 0.05,
                        }
                    ],
                    "ended_turn_via_rlm": False,
                    "inbox_wakeup": None,
                }
            ],
            "subagents": subagents or [],
        },
    )


def test_hybrid_ruler_strict_fail_below_pass() -> None:
    cfg = RulerConfig()
    # Best possible failing rollout (raw=1.0, ruler=1.0) strictly below worst passing rollout (ruler=0.0)
    max_fail = combine_verifiable_and_ruler(passed=False, raw_reward=1.0, ruler_score=1.0, cfg=cfg)
    min_pass = combine_verifiable_and_ruler(passed=True, raw_reward=1.0, ruler_score=0.0, cfg=cfg)
    best_pass = combine_verifiable_and_ruler(passed=True, raw_reward=1.0, ruler_score=1.0, cfg=cfg)
    assert max_fail < min_pass < best_pass
    assert best_pass == pytest.approx(1.0)
    # Scope violation always forced to 0.0
    assert combine_verifiable_and_ruler(
        passed=True, raw_reward=1.0, ruler_score=1.0, has_scope_violation=True, cfg=cfg
    ) == 0.0
    # Invalid weights rejected
    with pytest.raises(ValueError):
        RulerConfig(pass_base_reward=0.60, fail_raw_weight=0.45, fail_ruler_weight=0.20)


def test_ruler_workspace_serializes_root_and_subagent_traces() -> None:
    sub = {
        "rlm_child_id": "sub-01",
        "session_name": "worker_0",
        "status": "completed",
        "duration_ms": 1200,
        "tool_uses": 2,
        "prompt_preview": "Classify shard_0.jsonl",
        "turns": [{"turn_idx": 0, "code": "print('classified')", "output_preview": "classified", "is_error": False}],
        "answer_text": "Done shard_0",
        "error": None,
    }
    grp = [_make_ep(0, passed=True, raw_reward=1.0, subagents=[sub]), _make_ep(1, passed=False, raw_reward=0.0)]
    files = build_ruler_workspace_files(grp)
    assert "manifest.json" in files
    assert "rollouts/r0.json" in files
    assert "rollouts/r1.json" in files

    manifest = json.loads(files["manifest.json"])
    assert manifest["num_rollouts"] == 2
    assert "Classify all 300 unlabeled rows" in manifest["task_prompt"]
    assert manifest["rollouts_summary"][0]["num_subagents_logged"] == 1

    r0 = json.loads(files["rollouts/r0.json"])
    assert len(r0["root_turns"]) == 1
    assert len(r0["subagents"]) == 1
    assert r0["subagents"][0]["session_name"] == "worker_0"


def test_agentic_ruler_breaks_all_pass_and_all_fail_ties(tmp_path: Path) -> None:
    async def _run() -> None:
        all_pass_grp = [
            _make_ep(0, passed=True, raw_reward=1.0, turns=4, sleep_polls=0),
            _make_ep(1, passed=True, raw_reward=1.0, turns=18, sleep_polls=4),
        ]
        all_fail_grp = [
            _make_ep(0, passed=False, raw_reward=0.0, turns=6, sleep_polls=0),
            _make_ep(1, passed=False, raw_reward=0.0, turns=20, sleep_polls=5),
        ]

        # Scripted agentic judge reads manifest.json in Python and writes ruler_scores.json
        judge_code = (
            "import json\n"
            "m = json.load(open('manifest.json'))\n"
            "rows = m['rollouts_summary']\n"
            "scores = [0.95 if r['sleep_poll_calls'] == 0 else 0.15 for r in rows]\n"
            "json.dump({'scores': scores, 'rationale': 'clean orchestration beat sleep polling'}, open('ruler_scores.json', 'w'))\n"
            "print('wrote', scores)\n"
        )
        policy = ScriptedInklingPolicy(
            [
                render_inkling2_assistant_turn(reasoning="Inspect manifest and score.", python_code=judge_code),
                render_inkling2_assistant_turn(reasoning="Done.", content="Wrote ruler_scores.json."),
                render_inkling2_assistant_turn(reasoning="Inspect manifest and score.", python_code=judge_code),
                render_inkling2_assistant_turn(reasoning="Done.", content="Wrote ruler_scores.json."),
            ]
        )
        log_path = tmp_path / "ruler_judgments.jsonl"
        scorer = AgenticRulerScorer(
            judge_policy=policy,
            config=RulerConfig(judge_concurrency=1, save_judgments_path=log_path),
        )
        try:
            metrics = await scorer.score_batch([all_pass_grp, all_fail_grp], step=0)
        finally:
            await scorer.close()

        assert metrics["ruler/judge_parse_ok_rate"] == pytest.approx(1.0)
        assert metrics["ruler/all_pass_broken_rate"] == pytest.approx(1.0)
        assert metrics["ruler/all_fail_broken_rate"] == pytest.approx(1.0)
        # Clean passing rollout strictly outscores messy passing rollout, and both beat failing rollouts
        assert all_pass_grp[0].reward > all_pass_grp[1].reward
        assert all_pass_grp[1].reward > all_fail_grp[0].reward > all_fail_grp[1].reward
        assert all_pass_grp[0].raw_reward == pytest.approx(1.0)
        assert all_fail_grp[0].raw_reward == pytest.approx(0.0)
        lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2
        assert all(rec["ok"] for rec in lines)

    asyncio.run(_run())


def test_agentic_ruler_fallback_on_malformed_judge_output() -> None:
    async def _run() -> None:
        grp = [
            _make_ep(0, passed=True, raw_reward=1.0),
            _make_ep(1, passed=False, raw_reward=0.25),
        ]
        policy = ScriptedInklingPolicy(
            [
                render_inkling2_assistant_turn(reasoning="Oops.", content="I forgot to write scores."),
                render_inkling2_assistant_turn(reasoning="Still bad.", content="not json either"),
            ]
        )
        scorer = AgenticRulerScorer(judge_policy=policy, config=RulerConfig(judge_concurrency=1))
        try:
            metrics = await scorer.score_batch([grp], step=1)
        finally:
            await scorer.close()

        assert metrics["ruler/judge_parse_ok_rate"] == pytest.approx(0.0)
        assert grp[0].reward == pytest.approx(1.0)
        assert grp[1].reward == pytest.approx(0.25)

    asyncio.run(_run())


def test_turn_level_ruler_per_turn_normalized_advantages_and_strict_masking() -> None:
    """Verify Turn-Level RULER parses turn_scores, normalizes per-turn, flips sloppy turns negative, and preserves mask==0."""
    from inkling_prime_rl.tito import TITOSegment
    from inkling_prime_rl.train import RolloutBatch, build_training_datums_from_batch

    def _build_2turn_seg(turn_indices: tuple[int, int]) -> TITOSegment:
        seg = TITOSegment(segment_index=0)
        seg.append_span([10, 11, 12], kind="prompt", turn_index=0, trainable=False)
        seg.append_span([20, 21, 22], kind="assistant", turn_index=turn_indices[0], trainable=True, logprobs=[-0.5, -0.4, -0.3])
        seg.append_span([30, 31], kind="tool_stdout", turn_index=turn_indices[0], trainable=False)
        seg.append_span([40, 41, 42], kind="assistant", turn_index=turn_indices[1], trainable=True, logprobs=[-0.6, -0.5, -0.2])
        return seg

    async def _run() -> None:
        # Episode 0 passes with a crisp turn 0 (+1.0) and a sloppy turn 2 (-1.0)
        # Episode 1 fails with a good turn 0 (+0.8) and a fatal premature end_turn turn 2 (-1.0)
        ep0 = _make_ep(0, passed=True, raw_reward=1.0, turns=2)
        ep0.segments = [_build_2turn_seg((0, 2))]
        ep1 = _make_ep(1, passed=False, raw_reward=0.0, turns=2)
        ep1.segments = [_build_2turn_seg((0, 2))]

        judge_code = (
            "import json\n"
            "payload = {\n"
            "  'scores': [0.85, 0.20],\n"
            "  'turn_scores': [{'0': 1.0, '2': -1.0}, {'0': 0.8, '2': -1.0}],\n"
            "  'rationale': 'turn 0 strong in both; turn 2 sloppy/premature in both'\n"
            "}\n"
            "json.dump(payload, open('ruler_scores.json', 'w'))\n"
        )
        policy = ScriptedInklingPolicy(
            [
                render_inkling2_assistant_turn(reasoning="Score episodes and turns.", python_code=judge_code),
                render_inkling2_assistant_turn(reasoning="Done.", content="Wrote ruler_scores.json."),
            ]
        )
        scorer = AgenticRulerScorer(
            judge_policy=policy,
            config=RulerConfig(judge_concurrency=1, enable_turn_scores=True),
        )
        try:
            r_metrics = await scorer.score_batch([[ep0, ep1]], step=0)
        finally:
            await scorer.close()

        assert r_metrics["ruler/judge_parse_ok_rate"] == pytest.approx(1.0)
        assert r_metrics["ruler/turn_scores_present_rate"] == pytest.approx(1.0)
        assert ep0.turn_scores == {0: 1.0, 2: -1.0}
        assert ep1.turn_scores == {0: 0.8, 2: -1.0}

        batch = RolloutBatch(step=0, policy_version=0, grouped_episodes=[[ep0, ep1]], rollout_wall_seconds=1.0)
        datums, d_metrics = build_training_datums_from_batch(
            batch,
            normalize_by_std=False,
            length_norm="constant",
            dr_grpo_max_tokens=100,
            turn_credit_weight=0.5,
        )
        assert len(datums) == 2
        assert d_metrics["turn_credit/tagged_turns"] == 4.0
        assert d_metrics["turn_credit/sign_flips"] >= 1.0

        # Check Datum 0 (passing episode):
        # - Non-trainable tokens (prompt + tool_stdout) MUST have advantage == 0.0
        # - Turn 0 (+1.0) MUST have higher positive advantage than Turn 2 (-1.0)
        # - Turn 2 (-1.0) MUST flip negative despite the episode passing!
        d0_mask = datums[0].loss_fn_inputs["mask"].tolist()
        d0_adv = datums[0].loss_fn_inputs["advantages"].tolist()
        for m, a in zip(d0_mask, d0_adv, strict=True):
            if m == 0.0:
                assert a == 0.0
        # Tokens layout in segment: [prompt(0,1,2), turn0(3,4,5), stdout(6,7), turn2(8,9,10)]
        # Shifted target indices:   [prompt(0,1),   turn0(2,3,4), stdout(5,6), turn2(7,8,9)]
        turn0_adv_ep0 = d0_adv[2]
        turn2_adv_ep0 = d0_adv[7]
        assert turn0_adv_ep0 > 0.0
        assert turn2_adv_ep0 < 0.0  # Sloppy turn inside passing episode flipped negative!

        # Check Datum 1 (failing episode): good turn 0 strictly protected relative to bad turn 2
        d1_adv = datums[1].loss_fn_inputs["advantages"].tolist()
        assert d1_adv[2] > d1_adv[7]

    asyncio.run(_run())


def test_agentic_ruler_no_tool_json_retry_recovers_max_turns_truncation() -> None:
    """When judge hits judge_max_turns before writing ruler_scores.json, no-tool retry recovers JSON."""
    async def _run() -> None:
        grp = [
            _make_ep(0, passed=True, raw_reward=1.0, turns=4, sleep_polls=0),
            _make_ep(1, passed=True, raw_reward=1.0, turns=16, sleep_polls=3),
        ]
        # Judge spends both allowed tool turns inspecting and hits max_turns=2 without writing ruler_scores.json,
        # then receives the tool-free finalization prompt and outputs the JSON directly!
        retry_json = json.dumps(
            {
                "scores": [0.95, 0.45],
                "turn_scores": [{"0": 0.9}, {"0": -0.8}],
                "rationale": "recovered via no-tool finalization pass",
            }
        )
        policy = ScriptedInklingPolicy(
            [
                render_inkling2_assistant_turn(reasoning="Inspect manifest.", python_code="print(open('manifest.json').read()[:120])"),
                render_inkling2_assistant_turn(reasoning="Inspect r0.", python_code="print('checked r0 and r1')"),
                # 3rd sample comes from _force_json_finalization (tools=None)!
                render_inkling2_assistant_turn(reasoning="Output JSON now.", content=retry_json),
            ]
        )
        scorer = AgenticRulerScorer(
            judge_policy=policy,
            config=RulerConfig(
                judge_max_turns=2,
                judge_concurrency=1,
                enable_turn_scores=True,
                enable_no_tool_retry=True,
            ),
        )
        try:
            metrics = await scorer.score_batch([grp], step=0)
        finally:
            await scorer.close()

        assert metrics["ruler/judge_parse_ok_rate"] == pytest.approx(1.0)
        assert metrics["ruler/judge_retry_recovered_rate"] == pytest.approx(1.0)
        assert metrics["ruler/turn_scores_present_rate"] == pytest.approx(1.0)
        assert grp[0].reward > grp[1].reward
        assert grp[0].turn_scores == {0: 0.9}
        assert grp[1].turn_scores == {0: -0.8}

    asyncio.run(_run())
