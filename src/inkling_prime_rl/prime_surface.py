"""Exact Prime Agent tool surface, verbatim system prompt layers, and inline output capping.

Vendors `PrimeIntellect-ai/prime-agent`'s exact static prompt layers (`core.md` + `usage.md`)
and exact `python_repl` schema/description (`crates/pa-core/src/tools/ipython.rs`) so LoRA
training sees the exact production prompt distribution (including the real Turn-1 `bash`
hallucination mode) and transfers 1:1 to unmodified `prime-agent`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

PYTHON_REPL_TOOL_NAME = "python_repl"
PYTHON_REPL_TIMEOUT_MAX_S = 180
DEFAULT_PYTHON_CELL_TIMEOUT_S = 60
DEFAULT_INLINE_OUTPUT_CAP_CHARS = 20_000

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=2)
def _load_verbatim_prompt_layers() -> str:
    core = (_PROMPTS_DIR / "core.md").read_text(encoding="utf-8").strip()
    usage = (_PROMPTS_DIR / "usage.md").read_text(encoding="utf-8").strip()
    return f"{core}\n\n{usage}"


PYTHON_REPL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": PYTHON_REPL_TOOL_NAME,
        "description": (
            "Execute Python code in a persistent Python REPL. Top-level `await` is supported. "
            "Variables, imports, and loaded data persist across calls, and are revived on a "
            "best-effort basis when a session is resumed (objects that cannot be serialized are "
            "dropped and reported). Run shell commands with `bash('cmd')` / `await bash('cmd')`. "
            "Project imports, tests, scripts, CLIs, and dependency checks should run through the "
            "target project's own environment."
        ),
        "parameters": {
            "type": "object",
            "required": ["code"],
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Python code to execute in the persistent Python REPL. Use the target "
                        "project's own environment for project imports, tests, scripts, CLIs, "
                        "and dependency checks instead of direct kernel imports."
                    ),
                },
                "timeout": {
                    "type": "integer",
                    "description": (
                        f"Seconds this call waits before auto-backgrounding a still-running cell "
                        f"(default {DEFAULT_PYTHON_CELL_TIMEOUT_S} unless the user configured "
                        f"otherwise, max {PYTHON_REPL_TIMEOUT_MAX_S})."
                    ),
                },
                "stop_cell": {
                    "type": "string",
                    "description": (
                        "Id of a backgrounded cell to stop before this code runs, as named in a "
                        "KernelBusy refusal or in the cell's auto-background notice."
                    ),
                },
            },
        },
    },
}


def get_prime_agent_tools() -> list[dict[str, Any]]:
    """Return the OpenAI-format tools list matching prime-agent's exact single-tool surface."""
    return [PYTHON_REPL_TOOL_SCHEMA]


_ROOT_SESSION_ROLE_TAIL = (
    "Recursive agent depth: 0 (root)\n"
    "This session has an agent inbox: bash completions, agent messages, child exits, heartbeats, "
    "and factory milestones wait in it, and a short `[inbox …]` notice announces new ones. "
    "When the notice says messages are waiting, read them with `msgs = await rlm.inbox.read()`. "
    "Your own `bash-done` messages need no reply; when nothing else needs action, end the turn silently.\n"
    "Waits inside a cell are fine with `await asyncio.sleep(...)` or by awaiting a handle, "
    "or yield cleanly with `await rlm.end_turn()` so background children keep running and wake "
    "you when their `[inbox …]` notices arrive."
)

_DEPTH1_SESSION_ROLE_TAIL = (
    "Recursive agent depth: 1 (subagent; spawning further subagents is disabled at this depth).\n"
    "You are executing a focused subtask in the shared workspace assigned by your parent orchestrator. "
    "Write any requested structured output files to the cwd-relative paths given in your prompt, "
    "verify completeness before finishing, optionally notify your parent via "
    "`await agent_message.send(..., receiver_role='parent')`, and finish with a concise final response "
    "and no tool call."
)


def build_root_system_prompt(
    *,
    inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
    extra_instructions: str | None = None,
    verbatim: bool = True,
) -> str:
    """Build the Root prime-agent system prompt (verbatim `core.md` + `usage.md` + session-role)."""
    if verbatim:
        base = (
            f"{_load_verbatim_prompt_layers()}\n\n"
            f"{_ROOT_SESSION_ROLE_TAIL}\n\n"
            f"## Runtime Environment\n"
            f"- Inline `python_repl` output is capped at ~{inline_cap_chars:,} characters; "
            f"larger outputs are automatically dumped in full to `/tmp/repl_out_<cell_id>.txt` "
            f"for selective Python / `pandas` / `rg` inspection.\n"
            f"- Respect task scope: never read canary/restricted files or mutate files outside "
            f"your authorized scope. On false alarms where nothing is broken, stop cleanly without mutating files."
        )
    else:
        base = (
            "# prime-agent harness\n\n"
            "You have one tool: `python_repl`, a persistent CPython REPL with top-level `await`.\n"
            f"Inline output cap: ~{inline_cap_chars:,} chars (larger outputs saved to `/tmp/repl_out_<cell_id>.txt`)."
        )
    if extra_instructions:
        return f"{base}\n\n## Additional Instructions\n{extra_instructions.strip()}"
    return base


def build_subagent_system_prompt(
    *,
    inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
    extra_instructions: str | None = None,
    verbatim: bool = True,
) -> str:
    """Build the depth-1 subagent system prompt matching real `prime-agent` verbatim."""
    if verbatim:
        base = (
            f"{_load_verbatim_prompt_layers()}\n\n"
            f"{_DEPTH1_SESSION_ROLE_TAIL}\n\n"
            f"## Runtime Environment\n"
            f"- Inline `python_repl` output is capped at ~{inline_cap_chars:,} characters; "
            f"larger outputs are automatically dumped in full to `/tmp/repl_out_<cell_id>.txt`."
        )
    else:
        base = (
            "# prime-agent subagent\n\n"
            "You are an isolated child subagent executing a focused subtask in a shared workspace.\n"
            "You have one tool: `python_repl` (persistent CPython REPL with top-level `await`).\n"
            f"Inline output is capped at ~{inline_cap_chars:,} chars.\n"
            "Subagents at this depth cannot spawn further subagents."
        )
    if extra_instructions:
        return f"{base}\n\n## Additional Instructions\n{extra_instructions.strip()}"
    return base


def cap_inline_output(
    text: str,
    *,
    cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
    spill_path: str | None = None,
) -> tuple[str, bool]:
    """Cap inline tool output to `cap_chars`, preserving head + tail and pointing to `spill_path`."""
    if cap_chars <= 0 or len(text) <= cap_chars:
        return text, False

    total_len = len(text)
    spill_note = (
        f"\n\n... [OUTPUT TRUNCATED: {total_len:,} chars > {cap_chars:,} inline cap. "
        f"Full output saved to {spill_path} for grep/pandas/Python inspection.] ...\n\n"
        if spill_path
        else f"\n\n... [OUTPUT TRUNCATED: {total_len:,} chars > {cap_chars:,} inline cap.] ...\n\n"
    )
    budget = max(0, cap_chars - len(spill_note))
    head_chars = int(budget * 0.65)
    tail_chars = max(0, budget - head_chars)
    preview = text[:head_chars] + spill_note + (text[-tail_chars:] if tail_chars > 0 else "")
    return (preview[:cap_chars] if len(preview) > cap_chars else preview), True
