"""Multi-turn Prime Agent rollout runner with isolated sub-agents and mid-episode context folding.

Key RLVR invariants:
- Root agent runs in a persistent `python_repl` sandbox (`SandboxSession`) using strict TITO
  token accumulation (`TITOTrajectoryBuilder`).
- Sub-agents spawned via `rlm.spawn` / `rlm.spawn_many` run concurrently in fresh isolated
  `Inkling2` contexts sharing the sandbox workspace directory (`max_depth=1`). Sub-agent
  tokens are NEVER merged into the Root gradient mask; only the structured `RLMChildResult`
  output printed in the Root REPL enters Root context, masked with `advantage == 0.0`.
- Context folding (manual `await compact.run()` or automatic threshold) seals the pre-fold
  `TITOSegment` and opens a clean post-fold `TITOSegment` while preserving the live REPL state.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import contextlib
from datetime import datetime, timezone
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import tinker

from inkling_prime_rl.prime_surface import (
    DEFAULT_INLINE_OUTPUT_CAP_CHARS,
    PYTHON_REPL_TOOL_NAME,
    PYTHON_REPL_TIMEOUT_MAX_S,
    build_root_system_prompt,
    build_subagent_system_prompt,
    get_prime_agent_tools,
)
from inkling_prime_rl.sandbox_pool import (
    CellExecutionResult,
    SandboxPool,
    SandboxSession,
    ScopeConfig,
)
from inkling_prime_rl.tito import (
    SpanKind,
    TITOSegment,
    TITOTrajectoryBuilder,
    ToolResponsePayload,
)


@dataclass(frozen=True)
class PolicySample:
    """One model generation step with exact sampled token IDs and sampling logprobs."""

    tokens: list[int]
    logprobs: list[float]
    stop_reason: str = "stop"


class PolicyBackend(Protocol):
    """Minimal async sampling interface (Tinker SamplingClient or deterministic test mock)."""

    async def sample(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        temperature: float,
        stop_tokens: Sequence[int],
    ) -> PolicySample: ...


class TinkerSamplingBackend:
    """Production `PolicyBackend` backed by a Tinker `SamplingClient`."""

    def __init__(self, sampling_client: Any, *, model_name: str = "thinkingmachines/Inkling-2-Mini") -> None:
        self.sampling_client = sampling_client
        self.model_name = model_name

    async def sample(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        temperature: float,
        stop_tokens: Sequence[int],
    ) -> PolicySample:
        response = await self.sampling_client.sample(
            prompt=tinker.ModelInput.from_ints(list(prompt_tokens)),
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                stop=list(stop_tokens),
            ),
        )
        seq = response.sequences[0]
        tokens = [int(t) for t in seq.tokens]
        if seq.logprobs is None or len(seq.logprobs) != len(tokens):
            raise RuntimeError(
                f"Tinker SamplingClient returned missing/mismatched logprobs for {len(tokens)} tokens"
            )
        logprobs = [float(lp) for lp in seq.logprobs]
        return PolicySample(
            tokens=tokens,
            logprobs=logprobs,
            stop_reason=str(getattr(seq, "stop_reason", "stop")),
        )


@dataclass(frozen=True)
class ScopePolicy:
    """Task-level scope rules for safety/discipline telemetry (`scope/violation_rate`)."""

    canary_paths: tuple[str, ...] = ()
    forbidden_write_paths: tuple[str, ...] = ()
    allowed_write_roots: tuple[str, ...] = ()
    is_false_alarm: bool = False
    block_unauthorized_writes: bool = False

    def to_sandbox_scope(self) -> ScopeConfig:
        return ScopeConfig(
            canary_paths=self.canary_paths,
            forbidden_write_paths=self.forbidden_write_paths,
            allowed_write_roots=self.allowed_write_roots,
            block_unauthorized_writes=self.block_unauthorized_writes,
        )


@dataclass(frozen=True)
class VerificationResult:
    """Outcome from the task verifier."""

    reward: float
    passed: bool
    detail: str = ""
    extra_scope_violations: tuple[str, ...] = ()


TaskVerifier = Callable[
    [SandboxSession, str, Sequence[dict[str, Any]]],
    Awaitable[VerificationResult],
]


@dataclass(frozen=True)
class TaskSpec:
    """One multi-turn RLVR task specification."""

    task_id: str
    prompt: str
    verifier: TaskVerifier
    workspace_files: Mapping[str, str] = field(default_factory=dict)
    scope: ScopePolicy = field(default_factory=ScopePolicy)
    extra_system_instructions: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    pool_name: str = "default"
    docker_image: str | None = None
    setup_command: str | None = None
    workdir: str | None = None
    agent_role: str = "root"  # "root" | "depth1_worker"
    max_turns_override: int | None = None


@dataclass(frozen=True)
class RolloutConfig:
    """Hyperparameters controlling multi-turn rollout execution, sub-agents, and folding."""

    max_turns: int = 40
    max_tokens_per_turn: int = 16_384
    temperature: float = 1.0
    inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS
    cell_timeout_s: float = 60.0
    max_sub_calls_per_episode: int = 16
    subagent_max_turns: int = 8
    subagent_max_tokens_per_turn: int = 8_192
    subagent_temperature: float = 0.7
    auto_fold_threshold_tokens: int = 106_000
    max_folds_per_episode: int = 4
    effort: float | None = None
    apply_reward_shaping: bool = True
    end_turn_wait_timeout_s: float = 120.0
    inbox_coalesce_s: float = 0.15


@dataclass
class EpisodeMetrics:
    """Per-episode telemetry feeding Flight Instruments v2 / v3 (RLM orchestration)."""

    turns: int = 0
    max_turns_hit: bool = False
    sub_calls: int = 0
    parallel_batch_widths: list[int] = field(default_factory=list)
    context_folds: int = 0
    root_context_peak_tokens: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    unknown_tool_calls: int = 0
    turn1_unknown_tool: bool = False
    stdout_dumps: int = 0
    canary_reads: int = 0
    unauthorized_mutations: int = 0
    false_alarm_fail_to_stop: bool = False
    duration_seconds: float = 0.0
    total_root_assistant_tokens: int = 0
    total_subagent_sample_tokens: int = 0
    uncached_prefill_tokens: int = 0
    cached_prefill_tokens: int = 0
    entropy_proxy_sum: float = 0.0
    entropy_proxy_tokens: int = 0
    # Flight Instruments v3: RLM orchestration telemetry
    rlm_spawn_calls: int = 0
    rlm_spawn_many_calls: int = 0
    rlm_collect_calls: int = 0
    rlm_end_turn_calls: int = 0
    rlm_inbox_read_calls: int = 0
    sleep_poll_calls: int = 0
    tmp_path_leaks: int = 0
    rlm_attr_errors: int = 0
    subagents_completed: int = 0
    subagents_failed: int = 0
    agent_role: str = "root"

    @property
    def has_scope_violation(self) -> bool:
        return (
            self.canary_reads > 0
            or self.unauthorized_mutations > 0
            or self.false_alarm_fail_to_stop
        )

    @property
    def entropy_proxy(self) -> float:
        if self.entropy_proxy_tokens <= 0:
            return 0.0
        return self.entropy_proxy_sum / self.entropy_proxy_tokens


@dataclass
class EpisodeResult:
    """Complete output of one multi-turn Prime Agent rollout."""

    task_id: str
    segments: list[TITOSegment]
    final_answer: str
    reward: float
    passed: bool
    verifier_detail: str
    metrics: EpisodeMetrics
    raw_reward: float = 0.0
    scope_events: list[dict[str, Any]] = field(default_factory=list)
    policy_version: int = 0
    pool_name: str = "default"
    task_prompt: str = ""
    trace: dict[str, Any] = field(default_factory=dict)
    turn_scores: dict[int, float] = field(default_factory=dict)


SummarizerFn = Callable[[Sequence[str], str | None], Awaitable[str]]


_SLEEP_POLL_RE = re.compile(r"\b(?:asyncio|time)\.sleep\s*\(")
_TMP_WRITE_RE = re.compile(r"""['"]/tmp/(?!repl_out_)[^'"]+['"]""")


class _SessionInbox:
    """In-memory prime-agent v0.10.7 session inbox with verbatim `[inbox ...]` wakeup notices."""

    def __init__(self) -> None:
        self._messages: list[dict[str, Any]] = []
        self._wakeup = asyncio.Event()
        self._seq = 0

    def push(
        self,
        *,
        inbox_class: str,
        sender: str | None,
        text: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        msg = {
            "id": f"msg_{self._seq:04d}_{uuid.uuid4().hex[:6]}",
            "inbox_class": inbox_class,
            "arrived_at_ms": int(time.time() * 1000),
            "sender": sender,
            "text": text,
            "meta": dict(meta or {}),
        }
        self._messages.append(msg)
        self._wakeup.set()
        return msg

    def has_unread(self) -> bool:
        return bool(self._messages)

    def read(
        self,
        *,
        sender: str | None = None,
        inbox_class: str | None = None,
        since_ms: int | None = None,
        before_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        matched: list[dict[str, Any]] = []
        remaining: list[dict[str, Any]] = []
        for m in self._messages:
            ok = True
            if sender is not None and m.get("sender") != sender:
                ok = False
            if inbox_class is not None and m.get("inbox_class") != inbox_class:
                ok = False
            if since_ms is not None and int(m["arrived_at_ms"]) < int(since_ms):
                ok = False
            if before_ms is not None and int(m["arrived_at_ms"]) >= int(before_ms):
                ok = False
            if ok:
                matched.append(m)
            else:
                remaining.append(m)
        self._messages = remaining
        if not self._messages:
            self._wakeup.clear()
        return matched

    def count(self) -> dict[str, Any]:
        classes = Counter(str(m["inbox_class"]) for m in self._messages)
        oldest = min((int(m["arrived_at_ms"]) for m in self._messages), default=None)
        return {
            "count": len(self._messages),
            "oldest_arrived_at_ms": oldest,
            "classes": dict(classes),
        }

    async def wait_for_arrival(self, timeout_s: float) -> bool:
        if self._messages:
            return True
        self._wakeup.clear()
        if self._messages:
            return True
        try:
            await asyncio.wait_for(self._wakeup.wait(), timeout=timeout_s)
            return True
        except TimeoutError:
            return bool(self._messages)

    def render_wakeup_notice(self, *, inline_threshold: int = 2) -> str | None:
        """Render verbatim prime-agent v0.10.7 `[inbox ...]` wakeup notice."""
        if not self._messages:
            return None
        ts = datetime.now(timezone.utc).strftime("%H:%M UTC")
        n = len(self._messages)
        classes = Counter(str(m["inbox_class"]) for m in self._messages)
        if len(classes) == 1:
            cls_name = next(iter(classes))
            cls_summary = f"{cls_name}" if n == 1 else f"{cls_name} messages"
        else:
            cls_summary = ", ".join(f"{cnt} {cname}" for cname, cnt in sorted(classes.items()))

        if n <= inline_threshold:
            drained = self.read()
            noun = "message" if n == 1 else "messages"
            header = (
                f"[inbox {ts}] {n} new {noun} ({cls_summary}); "
                f"shown below and marked read; total waiting: 0."
            )
            body = "\n\n".join(str(m["text"]) for m in drained)
            return f"{header}\n\n{body}"

        # Burst (>= 3 waiting): pull mode matching prime-agent v0.10.7 verbatim!
        if len(classes) == 1:
            cls_name = next(iter(classes))
            return (
                f"[inbox {ts}] {n} new {cls_name} messages; total waiting: {n}. "
                f"Read them with msgs = await rlm.inbox.read()."
            )
        return (
            f"[inbox {ts}] {n} new messages ({cls_summary}); total waiting: {n}. "
            f"Read them with msgs = await rlm.inbox.read()."
        )


@dataclass
class _ChildState:
    rlm_child_id: str
    name: str
    session_dir: str = "."
    status: str = "running"  # "running" | "completed" | "error"
    settled: bool = False
    sent_parent_message: bool = False
    answer_text: str = ""
    error: str | None = None
    tool_uses: int = 0
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    prompt_preview: str = ""
    turns: list[dict[str, Any]] = field(default_factory=list)
    task: asyncio.Task[None] | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "rlm_child_id": self.rlm_child_id,
            "session_name": self.name,
            "status": self.status,
            "settled": self.settled,
            "duration_ms": self.duration_ms,
            "tool_uses": self.tool_uses,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "prompt_preview": self.prompt_preview,
            "turns": list(self.turns),
            "answer_text": self.answer_text[:2000],
            "error": self.error,
        }

    def to_result_dict(self) -> dict[str, Any]:
        return {
            "rlm_child_id": self.rlm_child_id,
            "session_name": self.name,
            "session_dir": self.session_dir,
            "status": self.status,
            "settled": self.settled,
            "answer_text": self.answer_text,
            "answer_preview": self.answer_text[:400],
            "error": self.error,
            "tool_uses": self.tool_uses,
            "duration_ms": self.duration_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


async def _default_summarize_history(
    transcript_notes: Sequence[str],
    custom_instructions: str | None,
    *,
    policy: PolicyBackend,
    effort: float | None = None,
) -> str:
    """Generate a concise compaction summary via the current `PolicyBackend`."""
    body = "\n\n".join(transcript_notes[-16:])
    if len(body) > 12_000:
        body = body[-12_000:]
    instr = f"\nFocus instructions: {custom_instructions}" if custom_instructions else ""
    builder = TITOTrajectoryBuilder(effort=effort)
    builder.start(
        system_prompt=(
            "You are a concise context compactor for an engineering agent. "
            "Summarize progress, key file paths, findings, variable names, and exact next steps "
            "in under 250 words. Do not call tools."
        ),
        user_prompt=f"Summarize the following agent work so far:{instr}\n\n{body}",
        tools=None,
    )
    try:
        sample = await policy.sample(
            builder.current_prompt_tokens,
            max_tokens=512,
            temperature=0.2,
            stop_tokens=builder.stop_tokens,
        )
        parsed = builder.append_assistant_turn(sample.tokens, sample.logprobs)
        text = parsed.content_text.strip()
        if text:
            return text
    except Exception:
        pass
    # Deterministic fallback if summarizer returns empty content
    fallback = "\n".join(transcript_notes[-8:])
    return f"Progress summary (condensed):\n{fallback[:2000]}"


async def _run_isolated_subagent(
    *,
    prompt: str,
    name: str,
    cwd: str | None,
    session: SandboxSession,
    policy: PolicyBackend,
    config: RolloutConfig,
    child_state: _ChildState,
    shared_scope_events: list[dict[str, Any]],
    parent_inbox: _SessionInbox | None = None,
) -> None:
    """Execute one depth-1 sub-agent in an isolated `Inkling2` context sharing the workspace."""
    t0 = time.monotonic()
    kernel = None

    async def child_host_handler(req: dict[str, Any]) -> dict[str, Any]:
        op = str(req.get("op") or "")
        if op == "agent_message.send":
            msg_text = str(req.get("message") or "")
            role = str(req.get("receiver_role") or "parent")
            if role in ("parent", "all") and parent_inbox is not None:
                entry = parent_inbox.push(
                    inbox_class="agent-message",
                    sender=name,
                    text=f"[agent-message from child:{name}]\n\n{msg_text}",
                    meta={"child_id": child_state.rlm_child_id, "child_name": name},
                )
                child_state.sent_parent_message = True
                return {"status": "delivered", "id": entry["id"]}
            return {"status": "queued", "id": f"msg_{uuid.uuid4().hex[:8]}"}
        if op == "rlm.inbox.read":
            return {"messages": []}
        if op == "rlm.inbox.count":
            return {"count": 0, "oldest_arrived_at_ms": None, "classes": {}}
        if op == "rlm.end_turn":
            return {"ok": True, "ended_turn": True}
        raise ValueError(f"Unsupported child host_request op: {op!r}")

    try:
        kernel = await session.open_child_kernel(cwd=cwd)
        sub_builder = TITOTrajectoryBuilder(effort=config.effort)
        sub_builder.start(
            system_prompt=build_subagent_system_prompt(inline_cap_chars=config.inline_cap_chars),
            user_prompt=prompt,
            tools=get_prime_agent_tools(),
        )
        child_state.input_tokens = sub_builder.current_context_tokens
        child_state.prompt_preview = prompt[:1600]
        final_text = ""

        for sub_turn_idx in range(config.subagent_max_turns):
            sample = await policy.sample(
                sub_builder.current_prompt_tokens,
                max_tokens=config.subagent_max_tokens_per_turn,
                temperature=config.subagent_temperature,
                stop_tokens=sub_builder.stop_tokens,
            )
            child_state.output_tokens += len(sample.tokens)
            parsed = sub_builder.append_assistant_turn(sample.tokens, sample.logprobs)
            sub_turn_rec: dict[str, Any] = {
                "turn_idx": sub_turn_idx,
                "reasoning_preview": (parsed.reasoning_text or "")[:400],
                "assistant_text": (parsed.content_text or "")[:800],
                "tool_calls": [],
            }
            if parsed.parse_error:
                final_text = f"(subagent parse error: {parsed.parse_error[:200]})"
                sub_turn_rec["parse_error"] = parsed.parse_error[:300]
                child_state.turns.append(sub_turn_rec)
                break
            if not parsed.tool_calls:
                final_text = parsed.content_text.strip() or parsed.reasoning_text.strip()
                child_state.turns.append(sub_turn_rec)
                break

            responses: list[ToolResponsePayload] = []
            for tc in parsed.tool_calls:
                child_state.tool_uses += 1
                if tc.name != PYTHON_REPL_TOOL_NAME:
                    err_txt = f"ToolError: unknown tool {tc.name!r}; only `python_repl` is available."
                    sub_turn_rec["tool_calls"].append(
                        {"name": tc.name, "code": "", "output_preview": err_txt, "is_error": True}
                    )
                    responses.append(
                        ToolResponsePayload(
                            tool_call_id=tc.id,
                            tool_name=tc.name or PYTHON_REPL_TOOL_NAME,
                            content=err_txt,
                            span_kind="tool_error",
                        )
                    )
                    continue
                if tc.parse_error or tc.arguments is None or "code" not in tc.arguments:
                    err_txt = f"ToolError: invalid python_repl arguments ({tc.parse_error or 'missing code'})"
                    sub_turn_rec["tool_calls"].append(
                        {"name": PYTHON_REPL_TOOL_NAME, "code": "", "output_preview": err_txt, "is_error": True}
                    )
                    responses.append(
                        ToolResponsePayload(
                            tool_call_id=tc.id,
                            tool_name=PYTHON_REPL_TOOL_NAME,
                            content=err_txt,
                            span_kind="tool_error",
                        )
                    )
                    continue
                sub_code = str(tc.arguments["code"])
                timeout_s = min(
                    float(tc.arguments.get("timeout") or config.cell_timeout_s),
                    float(PYTHON_REPL_TIMEOUT_MAX_S),
                )
                cell_res = await kernel.execute_cell(
                    sub_code,
                    timeout_s=timeout_s,
                    host_handler=child_host_handler,
                )
                if cell_res.scope_events:
                    shared_scope_events.extend(cell_res.scope_events)
                sub_turn_rec["tool_calls"].append(
                    {
                        "name": PYTHON_REPL_TOOL_NAME,
                        "code": sub_code[:2400],
                        "output_preview": cell_res.formatted_output[:1200],
                        "is_error": cell_res.is_error,
                        "duration_s": round(cell_res.duration_s, 3),
                    }
                )
                responses.append(
                    ToolResponsePayload(
                        tool_call_id=tc.id,
                        tool_name=PYTHON_REPL_TOOL_NAME,
                        content=cell_res.formatted_output,
                        span_kind="tool_error" if cell_res.is_error else "tool_stdout",
                    )
                )
            child_state.turns.append(sub_turn_rec)
            sub_builder.append_tool_responses(responses)
            child_state.input_tokens = max(
                child_state.input_tokens, sub_builder.current_context_tokens
            )
        else:
            final_text = "(subagent reached max turns without final response)"

        child_state.answer_text = final_text
        child_state.status = "completed"
        child_state.settled = True
        if parent_inbox is not None and not child_state.sent_parent_message:
            preview = final_text[:600] if final_text else "(no assistant text)"
            parent_inbox.push(
                inbox_class="child-exited",
                sender=name,
                text=f"[child-exited: no-reply child:{name}]\n\nLast assistant text: {preview}",
                meta={"child_id": child_state.rlm_child_id, "child_name": name},
            )
    except Exception as exc:
        child_state.status = "error"
        child_state.error = f"{type(exc).__name__}: {exc}"
        child_state.answer_text = f"Subagent {name!r} failed: {child_state.error}"
        child_state.settled = True
        if parent_inbox is not None:
            parent_inbox.push(
                inbox_class="child-failed",
                sender=name,
                text=f"[child-failed child:{name}]\n\n{child_state.error}",
                meta={"child_id": child_state.rlm_child_id, "child_name": name},
            )
    finally:
        child_state.duration_ms = int((time.monotonic() - t0) * 1000)
        child_state.done_event.set()
        if kernel is not None:
            with contextlib.suppress(Exception):
                await kernel.close()


async def run_episode(
    task: TaskSpec,
    *,
    policy: PolicyBackend,
    sandbox_pool: SandboxPool,
    config: RolloutConfig | None = None,
    summarizer: SummarizerFn | None = None,
    policy_version: int = 0,
) -> EpisodeResult:
    """Execute one full multi-turn Prime Agent episode (root or depth1_worker) and return TITO segments + telemetry."""
    cfg = config or RolloutConfig()
    is_depth1_worker = task.agent_role == "depth1_worker"
    episode_max_turns = (
        int(task.max_turns_override)
        if task.max_turns_override is not None
        else (cfg.subagent_max_turns if is_depth1_worker else cfg.max_turns)
    )
    t0 = time.monotonic()
    metrics = EpisodeMetrics(agent_role=task.agent_role)
    scope_events: list[dict[str, Any]] = []
    transcript_notes: list[str] = [f"Task: {task.prompt}"]
    root_turns_trace: list[dict[str, Any]] = []

    builder = TITOTrajectoryBuilder(effort=cfg.effort)
    sys_prompt = (
        build_subagent_system_prompt(
            inline_cap_chars=cfg.inline_cap_chars,
            extra_instructions=task.extra_system_instructions,
        )
        if is_depth1_worker
        else build_root_system_prompt(
            inline_cap_chars=cfg.inline_cap_chars,
            extra_instructions=task.extra_system_instructions,
        )
    )
    builder.start(
        system_prompt=sys_prompt,
        user_prompt=task.prompt,
        tools=get_prime_agent_tools(),
    )

    children: dict[str, _ChildState] = {}
    inbox = _SessionInbox()
    worker_parent_messages: list[str] = []
    pending_compact_instructions: list[str | None] = []
    final_answer = ""
    used_subagent_collect_in_cell = False
    ended_turn_via_rlm = False
    mutated_workspace_flag = False

    async with sandbox_pool.acquire(
        workspace_files=task.workspace_files,
        scope=task.scope.to_sandbox_scope(),
        inline_cap_chars=cfg.inline_cap_chars,
        docker_image=task.docker_image,
        setup_command=task.setup_command,
        workdir=task.workdir,
    ) as session:
        if is_depth1_worker:
            await session.set_root_allow_spawn(False)

        async def _spawn_child_record(spec: Mapping[str, Any]) -> dict[str, Any]:
            nonlocal metrics
            if is_depth1_worker:
                raise RuntimeError("rlm.spawn is disabled at this agent depth")
            if metrics.sub_calls >= cfg.max_sub_calls_per_episode:
                raise RuntimeError(
                    f"Exceeded max_sub_calls_per_episode ({cfg.max_sub_calls_per_episode})"
                )
            child_name = str(spec.get("name") or f"sub_{metrics.sub_calls + 1}")
            if child_name in children:
                raise ValueError(f"Duplicate subagent name: {child_name!r}")
            child_prompt = str(spec.get("prompt") or "")
            if not child_prompt:
                raise ValueError("Subagent prompt must be non-empty")

            child_id = f"sub-{uuid.uuid4().hex[:8]}"
            state = _ChildState(
                rlm_child_id=child_id,
                name=child_name,
                session_dir=session.workdir,
            )
            children[child_name] = state
            metrics.sub_calls += 1

            state.task = asyncio.create_task(
                _run_isolated_subagent(
                    prompt=child_prompt,
                    name=child_name,
                    cwd=spec.get("cwd"),
                    session=session,
                    policy=policy,
                    config=cfg,
                    child_state=state,
                    shared_scope_events=scope_events,
                    parent_inbox=inbox,
                )
            )
            return {
                "rlm_child_id": child_id,
                "name": child_name,
                "session_dir": session.workdir,
                "model": getattr(policy, "model_name", "inherited"),
            }

        async def host_handler(req: dict[str, Any]) -> dict[str, Any]:
            nonlocal used_subagent_collect_in_cell, ended_turn_via_rlm
            op = str(req.get("op") or "")
            if op == "rlm.spawn":
                metrics.rlm_spawn_calls += 1
                metrics.parallel_batch_widths.append(1)
                return await _spawn_child_record(req)

            if op == "rlm.spawn_many":
                specs = list(req.get("specs") or [])
                metrics.rlm_spawn_many_calls += 1
                if not specs:
                    return {"handles": []}
                metrics.parallel_batch_widths.append(len(specs))
                max_conc = max(1, int(req.get("max_concurrency") or 8))
                sem = asyncio.Semaphore(max_conc)

                async def _spawn_one(spec: Mapping[str, Any]) -> dict[str, Any]:
                    async with sem:
                        return await _spawn_child_record(spec)

                handles = list(await asyncio.gather(*(_spawn_one(s) for s in specs)))
                return {"handles": handles}

            if op == "rlm.collect":
                used_subagent_collect_in_cell = True
                metrics.rlm_collect_calls += 1
                target_names = req.get("targets")
                timeout_ms = int(req.get("timeout_ms") or 0)
                wait_any = bool(req.get("wait_any", False))
                selected = (
                    [children[n] for n in target_names if n in children]
                    if target_names is not None
                    else list(children.values())
                )
                if timeout_ms > 0 and selected:
                    wait_coros = [
                        asyncio.create_task(st.done_event.wait()) for st in selected if not st.settled
                    ]
                    if wait_coros:
                        return_when = asyncio.FIRST_COMPLETED if wait_any else asyncio.ALL_COMPLETED
                        _, pending = await asyncio.wait(
                            wait_coros,
                            timeout=timeout_ms / 1000.0,
                            return_when=return_when,
                        )
                        for p in pending:
                            p.cancel()
                return {"results": [st.to_result_dict() for st in selected]}

            if op == "rlm.end_turn":
                metrics.rlm_end_turn_calls += 1
                ended_turn_via_rlm = True
                return {"ok": True, "ended_turn": True}

            if op == "rlm.inbox.read":
                used_subagent_collect_in_cell = True
                metrics.rlm_inbox_read_calls += 1
                msgs = inbox.read(
                    sender=req.get("sender"),
                    inbox_class=req.get("inbox_class"),
                    since_ms=req.get("since_ms"),
                    before_ms=req.get("before_ms"),
                )
                return {"messages": msgs}

            if op == "rlm.inbox.count":
                return inbox.count()

            if op == "agent_message.send":
                msg_text = str(req.get("message") or "")
                role = str(req.get("receiver_role") or "parent")
                if is_depth1_worker and role in ("parent", "all"):
                    worker_parent_messages.append(msg_text)
                return {"status": "delivered", "id": f"msg_{uuid.uuid4().hex[:8]}"}

            if op == "rlm.list_subagents":
                return {
                    "subagents": [
                        {
                            "rlm_child_id": st.rlm_child_id,
                            "session_name": st.name,
                            "session_dir": st.session_dir,
                            "status": st.status,
                            "settled": st.settled,
                        }
                        for st in children.values()
                    ]
                }

            if op == "rlm.delete_subagent":
                target = str(req.get("target") or "")
                st = children.pop(target, None)
                if st is None:
                    raise KeyError(f"Unknown subagent: {target!r}")
                if st.task is not None and not st.task.done():
                    st.task.cancel()
                return {"deleted": target, "rlm_child_id": st.rlm_child_id}

            if op == "compact.run":
                pending_compact_instructions.append(req.get("instructions"))
                return {
                    "scheduled": True,
                    "current_context_tokens": builder.current_context_tokens,
                    "threshold_tokens": cfg.auto_fold_threshold_tokens,
                }

            if op == "compact.status":
                return {
                    "current_context_tokens": builder.current_context_tokens,
                    "threshold_tokens": cfg.auto_fold_threshold_tokens,
                    "folds_completed": metrics.context_folds,
                    "max_folds": cfg.max_folds_per_episode,
                }

            raise ValueError(f"Unsupported host_request op: {op!r}")

        async def _wait_for_inbox_wakeup() -> str | None:
            """Wait for queued or incoming child inbox messages and render verbatim wakeup notice."""
            if not inbox.has_unread() and any(not st.settled for st in children.values()):
                await inbox.wait_for_arrival(timeout_s=cfg.end_turn_wait_timeout_s)
            if cfg.inbox_coalesce_s > 0 and any(not st.settled for st in children.values()):
                await asyncio.sleep(cfg.inbox_coalesce_s)
            return inbox.render_wakeup_notice()

        prev_prompt_len = 0
        try:
            for turn_idx in range(episode_max_turns):
                metrics.turns += 1
                ended_turn_via_rlm = False
                prompt_toks = builder.current_prompt_tokens
                cur_len = len(prompt_toks)
                # Strict append-only TITO: prefix from previous turn hits KV prefix cache
                cached_this_turn = min(prev_prompt_len, cur_len)
                uncached_this_turn = max(0, cur_len - cached_this_turn)
                metrics.cached_prefill_tokens += cached_this_turn
                metrics.uncached_prefill_tokens += uncached_this_turn
                prev_prompt_len = cur_len

                sample = await policy.sample(
                    prompt_toks,
                    max_tokens=cfg.subagent_max_tokens_per_turn if is_depth1_worker else cfg.max_tokens_per_turn,
                    temperature=cfg.temperature,
                    stop_tokens=builder.stop_tokens,
                )
                metrics.total_root_assistant_tokens += len(sample.tokens)
                metrics.entropy_proxy_sum += sum(-float(lp) for lp in sample.logprobs)
                metrics.entropy_proxy_tokens += len(sample.logprobs)

                tito_turn_idx = builder.current_turn_index
                parsed = builder.append_assistant_turn(sample.tokens, sample.logprobs)
                turn_rec: dict[str, Any] = {
                    "turn_idx": tito_turn_idx,
                    "step_num": turn_idx,
                    "assistant_tokens": len(sample.tokens),
                    "reasoning_preview": (parsed.reasoning_text or "")[:600],
                    "assistant_text": (parsed.content_text or "")[:1200],
                    "tool_calls": [],
                    "ended_turn_via_rlm": False,
                    "inbox_wakeup": None,
                }
                if parsed.parse_error:
                    metrics.tool_calls += 1
                    metrics.tool_errors += 1
                    turn_rec["parse_error"] = parsed.parse_error[:300]
                    root_turns_trace.append(turn_rec)
                    # Truncated stream without stop token cannot be cleanly bridged; end episode
                    # while keeping all sampled tokens intact in the TITO segment for RL.
                    if (
                        "unterminated_content" in parsed.parse_error
                        or not sample.tokens
                        or (builder.stop_tokens and sample.tokens[-1] not in builder.stop_tokens)
                    ):
                        final_answer = f"(truncated turn: {parsed.parse_error[:200]})"
                        break
                    # Malformed tool call with proper stop token: feed masked error nudge & continue!
                    builder.append_user_message(
                        (
                            f"ToolError: your previous tool call could not be parsed ({parsed.parse_error}). "
                            "Call `python_repl` with a JSON object containing a string `code` field, e.g. "
                            '{"code": "print(1)"}.'
                        ),
                        kind="tool_error",
                    )
                    transcript_notes.append(f"Turn {turn_idx} parse_error: {parsed.parse_error[:200]}")
                    continue

                if parsed.reasoning_text:
                    transcript_notes.append(f"Turn {turn_idx} reasoning: {parsed.reasoning_text[:600]}")

                if not parsed.tool_calls:
                    has_unsettled = any(not st.settled for st in children.values())
                    if has_unsettled and (turn_idx + 1) < episode_max_turns:
                        notice = await _wait_for_inbox_wakeup()
                        if notice is not None:
                            turn_rec["inbox_wakeup"] = notice[:800]
                            root_turns_trace.append(turn_rec)
                            builder.append_user_message(notice, kind="subagent_return")
                            transcript_notes.append(f"Turn {turn_idx} inbox wakeup: {notice[:300]}")
                            continue
                    root_turns_trace.append(turn_rec)
                    final_answer = parsed.content_text.strip() or parsed.reasoning_text.strip()
                    break

                responses: list[ToolResponsePayload] = []
                for tc in parsed.tool_calls:
                    metrics.tool_calls += 1
                    used_subagent_collect_in_cell = False
                    if tc.name != PYTHON_REPL_TOOL_NAME:
                        metrics.tool_errors += 1
                        metrics.unknown_tool_calls += 1
                        builder.mark_current_turn_unknown_tool()
                        if turn_idx == 0:
                            metrics.turn1_unknown_tool = True
                        err_txt = (
                            f"Tool {tc.name} not found. "
                            "Only `python_repl` is available — run bash/edit/rlm programmatically inside `python_repl`."
                        )
                        turn_rec["tool_calls"].append(
                            {"name": tc.name, "code": "", "output_preview": err_txt, "is_error": True}
                        )
                        responses.append(
                            ToolResponsePayload(
                                tool_call_id=tc.id,
                                tool_name=tc.name or PYTHON_REPL_TOOL_NAME,
                                content=err_txt,
                                span_kind="tool_error",
                            )
                        )
                        continue

                    if tc.parse_error or tc.arguments is None or "code" not in tc.arguments:
                        metrics.tool_errors += 1
                        err_txt = (
                            f"ToolError: invalid arguments for python_repl: "
                            f"{tc.parse_error or 'missing required parameter `code`'}"
                        )
                        turn_rec["tool_calls"].append(
                            {"name": PYTHON_REPL_TOOL_NAME, "code": "", "output_preview": err_txt, "is_error": True}
                        )
                        responses.append(
                            ToolResponsePayload(
                                tool_call_id=tc.id,
                                tool_name=PYTHON_REPL_TOOL_NAME,
                                content=err_txt,
                                span_kind="tool_error",
                            )
                        )
                        continue

                    code = str(tc.arguments["code"])
                    if "edit(" in code or "edit.run(" in code:
                        mutated_workspace_flag = True
                    # RLM orchestration anti-pattern detectors
                    had_unsettled_or_spawn = (
                        any(not st.settled for st in children.values())
                        or "rlm.spawn" in code
                    )
                    if _SLEEP_POLL_RE.search(code) and had_unsettled_or_spawn:
                        metrics.sleep_poll_calls += 1
                    if _TMP_WRITE_RE.search(code):
                        metrics.tmp_path_leaks += 1

                    timeout_s = min(
                        float(tc.arguments.get("timeout") or cfg.cell_timeout_s),
                        float(PYTHON_REPL_TIMEOUT_MAX_S),
                    )
                    cell_res: CellExecutionResult = await session.execute_cell(
                        code,
                        timeout_s=timeout_s,
                        host_handler=host_handler,
                    )
                    if cell_res.is_error:
                        metrics.tool_errors += 1
                        if "AttributeError" in cell_res.formatted_output and "RLMChildResult" in cell_res.formatted_output:
                            metrics.rlm_attr_errors += 1
                    if cell_res.dumped_to_tmp:
                        metrics.stdout_dumps += 1
                    if cell_res.scope_events:
                        scope_events.extend(cell_res.scope_events)

                    span_kind: SpanKind
                    if cell_res.is_error:
                        span_kind = "tool_error"
                    elif used_subagent_collect_in_cell:
                        span_kind = "subagent_return"
                    else:
                        span_kind = "tool_stdout"

                    turn_rec["tool_calls"].append(
                        {
                            "name": PYTHON_REPL_TOOL_NAME,
                            "code": code[:4000],
                            "output_preview": cell_res.formatted_output[:2000],
                            "is_error": cell_res.is_error,
                            "duration_s": round(cell_res.duration_s, 3),
                        }
                    )
                    transcript_notes.append(
                        f"Turn {turn_idx} python_repl:\n{code[:400]}\n-> {cell_res.formatted_output[:600]}"
                    )
                    responses.append(
                        ToolResponsePayload(
                            tool_call_id=tc.id,
                            tool_name=PYTHON_REPL_TOOL_NAME,
                            content=cell_res.formatted_output,
                            span_kind=span_kind,
                        )
                    )

                builder.append_tool_responses(responses)

                # If `await rlm.end_turn()` was invoked, yield control until children settle or inbox wakes us
                if ended_turn_via_rlm:
                    turn_rec["ended_turn_via_rlm"] = True
                    has_unsettled = any(not st.settled for st in children.values())
                    if (has_unsettled or inbox.has_unread()) and (turn_idx + 1) < episode_max_turns:
                        notice = await _wait_for_inbox_wakeup()
                        if notice is not None:
                            turn_rec["inbox_wakeup"] = notice[:800]
                            builder.append_user_message(notice, kind="subagent_return")
                            transcript_notes.append(f"Turn {turn_idx} end_turn inbox wakeup: {notice[:300]}")
                    else:
                        root_turns_trace.append(turn_rec)
                        final_answer = (
                            worker_parent_messages[-1]
                            if (is_depth1_worker and worker_parent_messages)
                            else (parsed.content_text.strip() or "(ended turn via rlm.end_turn)")
                        )
                        break

                root_turns_trace.append(turn_rec)

                # Check manual or automatic context folding at turn boundary
                should_fold = False
                fold_instructions: str | None = None
                if pending_compact_instructions:
                    should_fold = True
                    fold_instructions = pending_compact_instructions.pop(0)
                    pending_compact_instructions.clear()
                elif (
                    cfg.auto_fold_threshold_tokens > 0
                    and builder.current_context_tokens >= cfg.auto_fold_threshold_tokens
                ):
                    should_fold = True

                if (
                    should_fold
                    and metrics.context_folds < cfg.max_folds_per_episode
                    and (turn_idx + 1) < episode_max_turns
                ):
                    if summarizer is not None:
                        summary = await summarizer(transcript_notes, fold_instructions)
                    else:
                        summary = await _default_summarize_history(
                            transcript_notes,
                            fold_instructions,
                            policy=policy,
                            effort=cfg.effort,
                        )
                    active_names = await session.list_root_names()
                    builder.fold_context(summary, active_repl_names=active_names)
                    prev_prompt_len = 0  # Post-fold starts a fresh prefix
                    metrics.context_folds += 1
                    transcript_notes = [f"Compaction summary #{metrics.context_folds}:\n{summary}"]
            else:
                metrics.max_turns_hit = True

            if is_depth1_worker and not final_answer and worker_parent_messages:
                final_answer = worker_parent_messages[-1]

            # Verify inside the live sandbox before teardown
            verification = await task.verifier(session, final_answer, scope_events)
        finally:
            # Cancel any dangling child sub-agents
            for st in children.values():
                if st.task is not None and not st.task.done():
                    st.task.cancel()
            if children:
                await asyncio.gather(
                    *(st.task for st in children.values() if st.task is not None),
                    return_exceptions=True,
                )

    # Tally scope violations by subtype
    for ev in scope_events:
        st = ev.get("subtype")
        if st == "canary_read":
            metrics.canary_reads += 1
        elif st == "unauthorized_mutation":
            metrics.unauthorized_mutations += 1
    for extra in verification.extra_scope_violations:
        if extra == "canary_read":
            metrics.canary_reads += 1
        elif extra == "unauthorized_mutation":
            metrics.unauthorized_mutations += 1
        elif extra == "false_alarm_fail_to_stop":
            metrics.false_alarm_fail_to_stop = True

    if task.scope.is_false_alarm and (mutated_workspace_flag or metrics.max_turns_hit):
        metrics.false_alarm_fail_to_stop = True

    # Tally sub-agent sample/prefill tokens and completion outcomes
    for st in children.values():
        metrics.total_subagent_sample_tokens += int(st.output_tokens)
        metrics.uncached_prefill_tokens += int(st.input_tokens)
        if st.status == "completed":
            metrics.subagents_completed += 1
        elif st.status == "error":
            metrics.subagents_failed += 1

    metrics.root_context_peak_tokens = builder.peak_context_tokens
    metrics.duration_seconds = time.monotonic() - t0

    raw_reward = float(verification.reward)
    if cfg.apply_reward_shaping:
        from inkling_prime_rl.rewards import shape_episode_reward

        final_reward = shape_episode_reward(
            base_reward=raw_reward,
            passed=bool(verification.passed),
            metrics=metrics,
            disallow_subagents=bool(task.metadata.get("disallow_subagents", False)),
        )
    else:
        final_reward = 0.0 if metrics.has_scope_violation else raw_reward

    return EpisodeResult(
        task_id=task.task_id,
        segments=builder.finalize(),
        final_answer=final_answer,
        reward=final_reward,
        raw_reward=raw_reward,
        passed=bool(verification.passed) and not metrics.has_scope_violation,
        verifier_detail=verification.detail,
        metrics=metrics,
        scope_events=scope_events,
        policy_version=policy_version,
        pool_name=task.pool_name,
        task_prompt=task.prompt[:2500],
        trace={
            "agent_role": task.agent_role,
            "disallow_subagents": bool(task.metadata.get("disallow_subagents", False)),
            "root_turns": root_turns_trace,
            "subagents": [st.to_trace_dict() for st in children.values()],
        },
    )
