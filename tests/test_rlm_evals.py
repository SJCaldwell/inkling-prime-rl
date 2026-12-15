"""Unit tests for the local RLM paper eval harness (`rlm_evals/`)."""

from __future__ import annotations

import json
from pathlib import Path

from rlm_evals.datasets import load_s_niah
from rlm_evals.oolong_pairs_spec import (
    OOLONG_PAIRS_SPECS,
    parse_labeled_trec_context,
    solve_pairs,
)
from rlm_evals.prime_runner import (
    build_task_prompt,
    materialize_workspace,
    parse_prime_json_stream,
)
from rlm_evals.scorers import (
    parse_predicted_pairs,
    score_task,
)
from rlm_evals.types import EvalTask


def test_s_niah_generation_and_scoring(tmp_path: Path) -> None:
    tasks = load_s_niah(num_tasks=4, target_tokens=2048, seed=123)
    assert len(tasks) == 4
    for t in tasks:
        assert t.context_text is not None
        assert str(t.gold) in t.context_text
        score, exact, _ = score_task(t, f"I searched context.txt.\nANSWER: {t.gold}")
        assert score == 1.0 and exact == 1.0
        bad_score, bad_exact, _ = score_task(t, "ANSWER: 0000000")
        assert bad_score == 0.0 and bad_exact == 0.0

    materialize_workspace(tasks[0], tmp_path)
    assert (tmp_path / "context.txt").exists()
    prompt = build_task_prompt(tasks[0], tmp_path)
    assert "context.txt" in prompt
    assert tasks[0].question in prompt


def test_oolong_scoring_numeric_and_categorical() -> None:
    num_task = EvalTask(
        benchmark="oolong",
        task_id="o_num",
        question="How many numeric value instances?",
        gold="['42']",
        metadata={"answer_type": "ANSWER_TYPE.NUMERIC"},
    )
    assert score_task(num_task, "ANSWER: 42")[:2] == (1.0, 1.0)
    sc, ex, _ = score_task(num_task, "Final count:\nANSWER: 44")
    assert abs(sc - 0.75**2) < 1e-6 and ex == 0.0

    lbl_task = EvalTask(
        benchmark="oolong",
        task_id="o_lbl",
        question="Most common?",
        gold="['human being']",
        metadata={"answer_type": "ANSWER_TYPE.LABEL"},
    )
    assert score_task(lbl_task, "Label: human being")[:2] == (1.0, 1.0)
    assert score_task(lbl_task, "ANSWER: location")[:2] == (0.0, 0.0)

    cmp_task = EvalTask(
        benchmark="oolong",
        task_id="o_cmp",
        question="Compare X and Y",
        gold="['less common than']",
        metadata={"answer_type": "ANSWER_TYPE.COMPARISON"},
    )
    assert score_task(cmp_task, "ANSWER: less common than")[:2] == (1.0, 1.0)


def test_oolong_pairs_specs_and_f1_scorer() -> None:
    assert len(OOLONG_PAIRS_SPECS) == 20
    assert [s.task_num for s in OOLONG_PAIRS_SPECS] == list(range(1, 21))

    sample_labeled = "\n".join(
        [
            "Header line",
            "Date: Feb 10, 2023 || User: 100 || Instance: Who is X ? || Label: human being",
            "Date: Jan 01, 2023 || User: 200 || Instance: Who is Y ? || Label: human being",
            "Date: Mar 01, 2023 || User: 300 || Instance: Where is Z ? || Label: location",
            "Date: Apr 01, 2023 || User: 100 || Instance: What does IBM stand for ? || Label: abbreviation",
            "Date: May 01, 2023 || User: 100 || Instance: What car ? || Label: entity",
            "Date: Jun 01, 2023 || User: 300 || Instance: What bike ? || Label: entity",
        ]
    )
    users = parse_labeled_trec_context(sample_labeled)
    assert sorted(users) == [100, 200, 300]

    # Task 4: human being or location, AND all human being after Jan 6, 2023 -> users 100 & 300 (user 200 excluded!)
    t4_pairs = solve_pairs(users, OOLONG_PAIRS_SPECS[3])
    assert t4_pairs == [(100, 300)]

    # Task 11: one user has >=1 entity & >=1 abbreviation (user 100), other has ==1 entity (user 300; user 100 also ==1 entity but distinct pairs!)
    t11_pairs = solve_pairs(users, OOLONG_PAIRS_SPECS[10])
    assert t11_pairs == [(100, 300)]

    task = EvalTask(benchmark="oolong_pairs", task_id="op_t", question="q", gold=[(100, 200), (100, 300)])
    # Reversed order (200, 100) + duplicate should canonicalize cleanly
    pred_text = "(200, 100)\n(100, 200)\n(100, 400)\n"
    assert parse_predicted_pairs(pred_text) == {(100, 200), (100, 400)}
    f1, exact, det = score_task(task, pred_text)
    assert abs(f1 - 0.5) < 1e-6 and exact == 0.0 and det["tp"] == 1


def test_codeqa_and_browsecomp_scorers(tmp_path: Path) -> None:
    cq = EvalTask(benchmark="codeqa", task_id="cq1", question="q", gold="B")
    assert score_task(cq, "After checking the repo,\nANSWER: B")[:2] == (1.0, 1.0)
    assert score_task(cq, "The correct answer is (B).")[:2] == (1.0, 1.0)
    assert score_task(cq, "ANSWER: C")[:2] == (0.0, 0.0)

    bc = EvalTask(
        benchmark="browsecomp_plus",
        task_id="bc1",
        question="q",
        documents=[{"docid": "d1", "url": "http://ex", "text": "hello world"}],
        gold="Marie Curie",
    )
    materialize_workspace(bc, tmp_path)
    assert (tmp_path / "documents" / "doc_0000.txt").read_text(encoding="utf-8") == "hello world"
    assert (tmp_path / "documents_index.json").exists()
    assert score_task(bc, "ANSWER: Marie Curie")[:2] == (1.0, 1.0)
    assert score_task(bc, "ANSWER: The physicist Marie Curie won the prize.")[:2] == (1.0, 0.0)
    bc_acc = EvalTask(benchmark="browsecomp_plus", task_id="bc2", question="q", gold="Laura Lojo-Rodriguez")
    assert score_task(bc_acc, "ANSWER: Laura Lojo-Rodríguez")[:2] == (1.0, 1.0)


def test_parse_prime_json_stream_telemetry() -> None:
    events = [
        {"type": "agent_start"},
        {"type": "turn_start"},
        {"type": "tool_execution_start", "toolCallId": "c1", "toolName": "bash", "args": {"command": "ls"}},
        {"type": "tool_execution_end", "toolCallId": "c1", "toolName": "bash", "isError": True, "result": "Tool bash not found"},
        {
            "type": "turn_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "oops"}],
                "usage": {"input": 1000, "output": 120, "cacheRead": 200, "totalTokens": 1320},
            },
            "toolResults": [],
        },
        {"type": "turn_start"},
        {
            "type": "tool_execution_start",
            "toolCallId": "c2",
            "toolName": "python_repl",
            "args": {"code": "res = rlm.spawn_many([{'prompt': 'a'}, {'prompt': 'b'}])\nprint(len(res))"},
        },
        {"type": "tool_execution_end", "toolCallId": "c2", "toolName": "python_repl", "isError": False, "result": "2"},
        {
            "type": "turn_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done.\nANSWER: 42"}],
                "usage": {"input": 1500, "output": 80, "cacheRead": 1000, "totalTokens": 2580},
            },
            "toolResults": [],
        },
        {"type": "agent_end", "messages": [{"role": "assistant", "content": [{"type": "text", "text": "Done.\nANSWER: 42"}]}]},
    ]
    ndjson = "\n".join(json.dumps(e) for e in events)
    final_text, telem, parsed = parse_prime_json_stream(ndjson)
    assert len(parsed) == len(events)
    assert final_text == "Done.\nANSWER: 42"
    assert telem.turns == 2
    assert telem.tool_calls == 2
    assert telem.tool_errors == 1
    assert telem.unknown_tool_calls == 1
    assert telem.turn1_unknown_tool is True
    assert telem.turn1_tool_names == ["bash"]
    assert telem.python_repl_calls == 1
    assert telem.subagent_spawn_many_calls == 1
    assert telem.input_tokens == 2500
    assert telem.output_tokens == 200
    assert telem.cache_read_tokens == 1200
    assert telem.total_tokens == 3900
