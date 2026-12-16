"""Headless `prime-agent` executor and `--mode json` telemetry parser."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any

from rlm_evals.scorers import score_task
from rlm_evals.types import EvalTask, PrimeTelemetry, TaskResult

DEFAULT_PRIME_BIN = str(Path.home() / ".local" / "bin" / "prime-agent")

_RLM_SPAWN_RE = re.compile(r"\brlm\.spawn\s*\(")
_RLM_SPAWN_MANY_RE = re.compile(r"\brlm\.spawn_many\s*\(")
_RLM_END_TURN_RE = re.compile(r"\brlm\.end_turn\s*\(")
_RLM_INBOX_READ_RE = re.compile(r"\brlm\.inbox\.read\s*\(")
_SLEEP_POLL_RE = re.compile(r"\b(?:asyncio|time)\.sleep\s*\(")
_TOOL_NOT_FOUND_RE = re.compile(r"tool\s+['\"]?[\w.-]+['\"]?\s+not\s+found", re.IGNORECASE)


def build_task_prompt(task: EvalTask, workspace: Path) -> str:
    """Build a clean, task-agnostic prompt with context offloaded to `workspace`."""
    if task.documents is not None:
        doc_count = len(task.documents)
        total_chars = task.context_chars
        context_block = (
            f"An offline document corpus for this task has been placed in the current working directory:\n"
            f"- `documents/` contains {doc_count} documents (`doc_0000.txt` .. `doc_{doc_count - 1:04d}.txt`), "
            f"totaling {total_chars:,} characters.\n"
            f"- `documents_index.json` lists each document's `index`, `docid`, `path`, `chars`, and `url`.\n\n"
            "Do NOT try to print the entire corpus into your context at once. Inspect it programmatically "
            "and break down semantic reading/filtering into manageable subtasks where helpful."
        )
    else:
        text = task.context_text or ""
        num_lines = text.count("\n") + (1 if text else 0)
        context_block = (
            f"The full input context for this task has been offloaded to `context.txt` in the current "
            f"working directory ({len(text):,} characters, {num_lines:,} lines).\n\n"
            "Do NOT try to print the entire `context.txt` into your context at once. Inspect its "
            "structure programmatically and break down semantic classification or deep reading into manageable subtasks."
        )

    if task.benchmark == "oolong_pairs":
        output_hint = (
            "Output requirement:\n"
            "- Return all matching unique pairs formatted as `(user_id_1, user_id_2)` with the lower ID first, "
            "one pair per line.\n"
            "- Because there may be many pairs, you may write the exact newline-separated pair list to "
            "`answer.txt` in the current working directory (recommended when there are >30 pairs) and then "
            "briefly confirm `WROTE answer.txt` in your final response, OR include the full pair list "
            "directly in your final response."
        )
    else:
        output_hint = (
            "Output requirement:\n"
            "- End your final response with a single clearly formatted final line starting with `ANSWER: ` "
            "(following any exact format specified in the question above)."
        )

    return (
        f"{context_block}\n\n"
        f"Task:\n{task.question}\n\n"
        f"{output_hint}"
    )


def materialize_workspace(task: EvalTask, workspace: Path) -> None:
    """Write the task's offloaded context into an isolated temporary workspace."""
    workspace.mkdir(parents=True, exist_ok=True)
    if task.documents is not None:
        docs_dir = workspace / "documents"
        docs_dir.mkdir(parents=True, exist_ok=True)
        index_rows: list[dict[str, Any]] = []
        for idx, doc in enumerate(task.documents):
            rel_path = f"documents/doc_{idx:04d}.txt"
            text = str(doc.get("text", ""))
            (workspace / rel_path).write_text(text, encoding="utf-8")
            index_rows.append(
                {
                    "index": idx,
                    "docid": str(doc.get("docid", f"doc_{idx}")),
                    "path": rel_path,
                    "chars": len(text),
                    "url": str(doc.get("url", "")),
                }
            )
        (workspace / "documents_index.json").write_text(
            json.dumps(index_rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    else:
        (workspace / "context.txt").write_text(task.context_text or "", encoding="utf-8")


def _extract_assistant_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type", "")).lower()
            if btype in ("text", "output_text") and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(p for p in parts if p).strip()
    return ""


def _extract_usage(message: dict[str, Any]) -> tuple[int, int, int, int]:
    usage = message.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0, 0
    inp = int(usage.get("input") or usage.get("inputTokens") or usage.get("prompt_tokens") or 0)
    out = int(usage.get("output") or usage.get("outputTokens") or usage.get("completion_tokens") or 0)
    cache_read = int(usage.get("cacheRead") or usage.get("cache_read") or usage.get("cache_read_tokens") or 0)
    total = int(usage.get("totalTokens") or usage.get("total_tokens") or (inp + out + cache_read))
    return inp, out, cache_read, total


def _extract_tool_code_text(args: Any) -> str:
    if isinstance(args, str):
        return args
    if isinstance(args, dict):
        for key in ("code", "script", "python", "source", "command", "input"):
            val = args.get(key)
            if isinstance(val, str):
                return val
        return json.dumps(args, ensure_ascii=False)
    return ""


def _extract_result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            return "\n".join(
                str(b.get("text", "")) for b in content if isinstance(b, dict) and "text" in b
            )
        if isinstance(content, str):
            return content
        return json.dumps(result, ensure_ascii=False)
    return ""


def parse_prime_json_stream(raw_stdout: str) -> tuple[str, PrimeTelemetry, list[dict[str, Any]]]:
    """Parse `prime-agent --mode json` NDJSON output into final text + RLM telemetry."""
    events: list[dict[str, Any]] = []
    telem = PrimeTelemetry()
    current_turn = 0
    last_assistant_text = ""

    for line in raw_stdout.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        events.append(ev)
        ev_type = str(ev.get("type", ""))

        if ev_type == "turn_start":
            current_turn += 1
        elif ev_type == "tool_execution_start":
            tool_name = str(ev.get("toolName") or ev.get("tool_name") or "unknown")
            telem.tool_calls += 1
            telem.tool_name_counts[tool_name] = telem.tool_name_counts.get(tool_name, 0) + 1
            is_unknown = tool_name != "python_repl"
            if is_unknown:
                telem.unknown_tool_calls += 1
            else:
                telem.python_repl_calls += 1
                code = _extract_tool_code_text(ev.get("args"))
                telem.subagent_spawn_calls += len(_RLM_SPAWN_RE.findall(code))
                telem.subagent_spawn_many_calls += len(_RLM_SPAWN_MANY_RE.findall(code))
                telem.rlm_end_turn_calls += len(_RLM_END_TURN_RE.findall(code))
                telem.rlm_inbox_read_calls += len(_RLM_INBOX_READ_RE.findall(code))
                if _SLEEP_POLL_RE.search(code):
                    telem.sleep_poll_calls += 1

            turn_idx = current_turn if current_turn > 0 else 1
            if turn_idx == 1:
                telem.turn1_tool_names.append(tool_name)
                if is_unknown:
                    telem.turn1_unknown_tool = True

        elif ev_type == "tool_execution_end":
            is_err = bool(ev.get("isError") or ev.get("is_error"))
            if is_err:
                telem.tool_errors += 1
                res_text = _extract_result_text(ev.get("result"))
                tool_name = str(ev.get("toolName") or ev.get("tool_name") or "")
                if tool_name == "python_repl" and _TOOL_NOT_FOUND_RE.search(res_text):
                    telem.unknown_tool_calls += 1

        elif ev_type == "turn_end":
            telem.turns += 1
            msg = ev.get("message")
            if isinstance(msg, dict):
                txt = _extract_assistant_text(msg)
                if txt:
                    last_assistant_text = txt
                inp, out, cr, tot = _extract_usage(msg)
                telem.input_tokens += inp
                telem.output_tokens += out
                telem.cache_read_tokens += cr
                telem.total_tokens += tot

        elif ev_type == "agent_end":
            if ev.get("aborted"):
                telem.aborted = True
            msgs = ev.get("messages")
            if isinstance(msgs, list):
                for m in msgs:
                    if not isinstance(m, dict):
                        continue
                    role = str(m.get("role", "")).lower()
                    if role == "assistant":
                        txt = _extract_assistant_text(m)
                        if txt:
                            last_assistant_text = txt
                    # Detect RLM child terminal notices / compactions recorded in agent history
                    ctype = str(m.get("customType", "")).lower()
                    mtype = str(m.get("type", "")).lower()
                    if "rlm_child" in ctype or "subagent" in ctype:
                        telem.rlm_child_notices += 1
                    if "compaction" in mtype or "compaction" in ctype:
                        telem.compactions += 1

    return last_assistant_text, telem, events


async def run_prime_task(
    task: EvalTask,
    *,
    run_name: str,
    provider: str,
    model: str,
    out_dir: Path,
    prime_bin: str = DEFAULT_PRIME_BIN,
    timeout_seconds: int = 420,
    thinking: str | None = None,
    api_key: str | None = None,
    append_system_prompt: str | None = None,
    keep_workspace: bool = False,
) -> TaskResult:
    """Run one `EvalTask` through unmodified headless `prime-agent` and score it."""
    task_out_dir = out_dir / task.benchmark
    task_out_dir.mkdir(parents=True, exist_ok=True)
    result_path = task_out_dir / f"{task.task_id}.json"
    events_path = task_out_dir / f"{task.task_id}.events.jsonl"

    workspace = Path(tempfile.mkdtemp(prefix=f"rlm_eval_{task.benchmark}_{task.task_id}_"))
    t0 = time.monotonic()
    error_msg: str | None = None
    raw_stdout = ""
    raw_stderr = ""
    exit_code = 0
    timed_out = False

    try:
        materialize_workspace(task, workspace)
        prompt = build_task_prompt(task, workspace)

        cmd = [
            prime_bin,
            "-p",
            "--mode",
            "json",
            "--no-session",
            "--no-skills",
            "--no-context-files",
            "--no-prompt-templates",
            "--no-themes",
            "--cwd",
            str(workspace),
            "--provider",
            provider,
            "--model",
            model,
        ]
        if thinking:
            cmd.extend(["--thinking", thinking])
        if api_key:
            cmd.extend(["--api-key", api_key])
        if append_system_prompt:
            cmd.extend(["--append-system-prompt", append_system_prompt])
        cmd.extend(["--", prompt])

        env = os.environ.copy()
        env["PRIME_AGENT_TELEMETRY"] = "0"
        env["DO_NOT_TRACK"] = "1"

        raw_stdout_path = workspace / "_prime_stdout.jsonl"
        raw_stderr_path = workspace / "_prime_stderr.log"

        with raw_stdout_path.open("wb") as fout, raw_stderr_path.open("wb") as ferr:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(workspace),
                stdout=fout,
                stderr=ferr,
                env=env,
            )
            try:
                exit_code = int(await asyncio.wait_for(proc.wait(), timeout=timeout_seconds))
            except asyncio.TimeoutError:
                timed_out = True
                error_msg = f"Timed out after {timeout_seconds}s"
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
                exit_code = -1

        raw_stdout = raw_stdout_path.read_text(encoding="utf-8", errors="replace")
        raw_stderr = raw_stderr_path.read_text(encoding="utf-8", errors="replace")

        final_text, telem, events = parse_prime_json_stream(raw_stdout)
        telem.wall_seconds = round(time.monotonic() - t0, 2)
        telem.exit_code = exit_code
        telem.timed_out = timed_out

        # Save non-delta events (skip noisy per-token `message_update` deltas) so traces stay compact & readable
        with events_path.open("w", encoding="utf-8") as ef:
            for ev in events:
                if ev.get("type") != "message_update":
                    ef.write(json.dumps(ev, ensure_ascii=False) + "\n")

        if exit_code != 0 and not timed_out and raw_stderr.strip():
            error_msg = raw_stderr.strip()[:500]

        # Check if agent wrote `answer.txt` in the workspace
        answer_file = workspace / "answer.txt"
        answer_file_text = ""
        if answer_file.exists():
            try:
                answer_file_text = answer_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                answer_file_text = ""

        if answer_file_text and (task.benchmark == "oolong_pairs" or not final_text):
            prediction = answer_file_text
            answer_source = "answer.txt"
        elif final_text:
            prediction = final_text
            answer_source = "final_text"
        elif answer_file_text:
            prediction = answer_file_text
            answer_source = "answer.txt"
        else:
            prediction = ""
            answer_source = "empty"

        score, exact, score_details = score_task(task, prediction)

        if isinstance(task.gold, list):
            gold_preview = f"list[{len(task.gold)}] sample={task.gold[:3]}"
        else:
            gold_preview = str(task.gold)[:200]

        res = TaskResult(
            run_name=run_name,
            provider=provider,
            model=model,
            benchmark=task.benchmark,
            task_id=task.task_id,
            score=round(float(score), 6),
            exact_match=round(float(exact), 6),
            prediction=prediction[:4000],
            gold_preview=gold_preview,
            answer_source=answer_source,
            telemetry=telem,
            score_details=score_details,
            metadata=task.metadata,
            error=error_msg,
        )
        result_path.write_text(json.dumps(res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return res
    finally:
        if not keep_workspace:
            shutil.rmtree(workspace, ignore_errors=True)
