"""Core data types for the local RLM benchmark harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvalTask:
    """One benchmark instance to execute inside headless `prime-agent`."""

    benchmark: str
    task_id: str
    question: str
    # Either a single string written to `context.txt` OR a list of {"docid", "url", "text"}
    # dicts written to `documents/doc_XXXX.txt` + `documents_index.json`.
    context_text: str | None = None
    documents: list[dict[str, Any]] | None = None
    # Ground-truth payload used exclusively by scorers (never shown to the agent).
    gold: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def context_chars(self) -> int:
        if self.context_text is not None:
            return len(self.context_text)
        if self.documents is not None:
            return sum(len(str(d.get("text", ""))) for d in self.documents)
        return 0


@dataclass
class PrimeTelemetry:
    """RLM and tool-use telemetry parsed from `prime-agent --mode json` events."""

    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    unknown_tool_calls: int = 0
    turn1_unknown_tool: bool = False
    turn1_tool_names: list[str] = field(default_factory=list)
    tool_name_counts: dict[str, int] = field(default_factory=dict)
    python_repl_calls: int = 0
    subagent_spawn_calls: int = 0
    subagent_spawn_many_calls: int = 0
    rlm_end_turn_calls: int = 0
    rlm_inbox_read_calls: int = 0
    sleep_poll_calls: int = 0
    rlm_child_notices: int = 0
    compactions: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0
    aborted: bool = False
    timed_out: bool = False
    exit_code: int = 0
    wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskResult:
    """Scored result of one `prime-agent` benchmark episode."""

    run_name: str
    provider: str
    model: str
    benchmark: str
    task_id: str
    score: float
    exact_match: float
    prediction: str
    gold_preview: str
    answer_source: str  # "final_text" | "answer.txt" | "empty"
    telemetry: PrimeTelemetry
    score_details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d
