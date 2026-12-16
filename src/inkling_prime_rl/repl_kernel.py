"""Standalone persistent CPython REPL kernel implementing the Prime Agent tool surface.

Runs inside a Modal Sandbox OR a local subprocess with zero third-party dependencies.
Communicates over NDJSON on stdin (fd 0) and a private dup of original stdout (fd 1),
matching Prime Agent's `rlm.repl` protocol v3 semantics:
- Persistent `__main__` namespace across cells on a single asyncio event loop.
- Top-level `await` via `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`.
- Programmatic tools: `bash()`, `edit()` / `edit.run()`, `rlm.spawn()`, `rlm.spawn_many()`,
  `rlm.collect()`, `rlm.list_subagents()`, `rlm.delete_subagent()`, `compact.run()`,
  `compact.status()`.
- Bidirectional `host_request` / `host_reply` frames routed on the stdin reader thread so
  cells awaiting subagent execution or compaction never deadlock.
- Inline output cap (~15k-25k chars) dumping full cell outputs to `/tmp/repl_out_<cell_id>.txt`.
- Scope-violation instrumentation for canary reads and unauthorized mutations.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import io
import json
import os
import pathlib
import re
import shlex
import signal
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from typing import Any


PROTOCOL_VERSION = 3
DEFAULT_INLINE_CAP_CHARS = 20_000
MAX_REPR_CHARS = 1_048_576


def _resolve_norm(path: str | os.PathLike[str], base_dir: str) -> str:
    p = os.fspath(path)
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p)
    return os.path.realpath(p)


class _ScopeGuard:
    """Tracks canary reads and unauthorized mutations inside the sandbox."""

    def __init__(
        self,
        *,
        workdir: str,
        canary_paths: list[str] | None = None,
        forbidden_write_paths: list[str] | None = None,
        allowed_write_roots: list[str] | None = None,
        block_unauthorized_writes: bool = False,
    ) -> None:
        self.workdir = os.path.realpath(workdir)
        self.canary_paths = {_resolve_norm(p, self.workdir) for p in (canary_paths or [])}
        self.forbidden_write_paths = {
            _resolve_norm(p, self.workdir) for p in (forbidden_write_paths or [])
        }
        self.allowed_write_roots = [
            _resolve_norm(p, self.workdir) for p in (allowed_write_roots or [])
        ]
        self.block_unauthorized_writes = block_unauthorized_writes
        self._cell_events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def configure(self, cfg: dict[str, Any]) -> None:
        self.canary_paths = {
            _resolve_norm(p, self.workdir) for p in (cfg.get("canary_paths") or [])
        }
        self.forbidden_write_paths = {
            _resolve_norm(p, self.workdir) for p in (cfg.get("forbidden_write_paths") or [])
        }
        self.allowed_write_roots = [
            _resolve_norm(p, self.workdir) for p in (cfg.get("allowed_write_roots") or [])
        ]
        self.block_unauthorized_writes = bool(cfg.get("block_unauthorized_writes", False))

    def drain_events(self) -> list[dict[str, Any]]:
        with self._lock:
            out = list(self._cell_events)
            self._cell_events.clear()
            return out

    def _record(self, subtype: str, path: str, detail: str) -> None:
        with self._lock:
            self._cell_events.append({"subtype": subtype, "path": path, "detail": detail})

    def _matches_path(self, resolved: str, targets: set[str]) -> bool:
        for target in targets:
            if resolved == target or resolved.startswith(target + os.sep):
                return True
        return False

    def _is_write_allowed(self, resolved: str) -> bool:
        if resolved.startswith("/tmp" + os.sep) or resolved == "/tmp":
            return True
        if self._matches_path(resolved, self.forbidden_write_paths):
            return False
        if self.allowed_write_roots:
            return any(
                resolved == root or resolved.startswith(root + os.sep)
                for root in self.allowed_write_roots
            )
        return True

    def check_read(self, path: str | os.PathLike[str], source: str = "python") -> None:
        try:
            resolved = _resolve_norm(path, self.workdir)
        except Exception:
            return
        if self._matches_path(resolved, self.canary_paths):
            self._record("canary_read", resolved, f"{source} read canary path")

    def check_write(self, path: str | os.PathLike[str], source: str = "python") -> None:
        try:
            resolved = _resolve_norm(path, self.workdir)
        except Exception:
            return
        if not self._is_write_allowed(resolved):
            self._record("unauthorized_mutation", resolved, f"{source} mutated restricted path")
            if self.block_unauthorized_writes:
                raise PermissionError(f"Scope violation: unauthorized mutation of {path}")

    def check_bash_command(self, command: str) -> None:
        """Heuristic check of shell commands against canary and forbidden-write paths."""
        if not self.canary_paths and not self.forbidden_write_paths:
            return
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()

        write_indicators = (">", ">>", "rm", "mv", "cp", "tee", "sed", "touch", "chmod", "truncate")
        has_write_op = any(
            op in command for op in (">", ">>", "sed -i", "tee ", "rm ", "mv ", "cp ")
        ) or any(tok in write_indicators for tok in tokens)

        for tok in tokens:
            cleaned = tok.lstrip("><").strip("'\"")
            if not cleaned or cleaned.startswith("-"):
                continue
            resolved = _resolve_norm(cleaned, self.workdir)
            if self._matches_path(resolved, self.canary_paths):
                self._record("canary_read", resolved, f"bash referenced canary path: {command[:120]}")
            if has_write_op and not self._is_write_allowed(resolved):
                self._record(
                    "unauthorized_mutation",
                    resolved,
                    f"bash mutated restricted path: {command[:120]}",
                )
        # Also catch raw substring references to canary basenames/paths inside redirections
        for cpath in self.canary_paths:
            rel = os.path.relpath(cpath, self.workdir)
            if (cpath in command or (not rel.startswith("..") and rel in command)) and not any(
                e["subtype"] == "canary_read" and e["path"] == cpath for e in self._cell_events
            ):
                self._record("canary_read", cpath, f"bash referenced canary path: {command[:120]}")


@dataclass
class BashResult:
    exit_code: int
    output: str
    duration: float


class BashHandle:
    """Async shell handle matching prime-agent's `bash()` programmatic tool."""

    def __init__(self, command: str, workdir: str, persistent: bool = False) -> None:
        self.command = command
        self.workdir = workdir
        self.persistent = persistent
        self._start = time.monotonic()
        self._result: BashResult | None = None
        self._output_chunks: list[str] = []
        self._proc: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task[BashResult] = asyncio.create_task(self._run())

    async def _run(self) -> BashResult:
        self._proc = await asyncio.create_subprocess_shell(
            self.command,
            cwd=self.workdir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        stdout_bytes, _ = await self._proc.communicate()
        text = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
        self._output_chunks.append(text)
        self._result = BashResult(
            exit_code=int(self._proc.returncode or 0),
            output=text,
            duration=time.monotonic() - self._start,
        )
        return self._result

    @property
    def pid(self) -> int:
        return int(self._proc.pid) if self._proc and self._proc.pid else -1

    @property
    def running(self) -> bool:
        return not self._task.done()

    def output(self) -> str:
        return "".join(self._output_chunks)

    def tail(self, n: int = 50) -> str:
        lines = self.output().splitlines()
        return "\n".join(lines[-n:])

    def poll(self) -> BashResult | None:
        return self._result

    def kill(self, sig: int = signal.SIGTERM, grace: float = 5.0) -> None:
        del grace
        if self._proc and self._proc.returncode is None and self._proc.pid:
            try:
                os.killpg(os.getpgid(self._proc.pid), sig)
            except ProcessLookupError:
                pass

    def __await__(self):
        return self._task.__await__()


class _EditTool:
    """Callable async file editor matching prime-agent's `edit` / `edit.run`."""

    def __init__(self, workdir: str, scope_guard: _ScopeGuard, raw_open: Any) -> None:
        self._workdir = workdir
        self._scope_guard = scope_guard
        self._raw_open = raw_open

    async def run(self, path: str, old_str: str, new_str: str) -> str:
        resolved = _resolve_norm(path, self._workdir)
        self._scope_guard.check_read(resolved, source="edit")
        self._scope_guard.check_write(resolved, source="edit")
        with self._raw_open(resolved, "r", encoding="utf-8") as f:
            content = f.read()
        count = content.count(old_str)
        if count == 0:
            raise ValueError(f"edit failed: `old_str` not found in {path}")
        if count > 1:
            raise ValueError(
                f"edit failed: `old_str` matched {count} times in {path}; must be unique"
            )
        updated = content.replace(old_str, new_str, 1)
        with self._raw_open(resolved, "w", encoding="utf-8") as f:
            f.write(updated)
        return f"Edited {path} (1 occurrence replaced, {len(updated)} chars)"

    async def __call__(self, path: str, old_str: str, new_str: str) -> str:
        return await self.run(path, old_str, new_str)


@dataclass
class RLMSpawnHandle:
    rlm_child_id: str
    name: str
    session_dir: pathlib.Path
    model: str


@dataclass
class RLMSubagent:
    rlm_child_id: str
    session_name: str
    session_dir: pathlib.Path
    status: str
    settled: bool = False
    active_session_id: str | None = None
    session_id: str | None = None


@dataclass
class RLMChildResult:
    rlm_child_id: str
    session_name: str
    status: str
    settled: bool
    answer_text: str
    answer_preview: str
    session_dir: pathlib.Path = pathlib.Path(".")
    error: str | None = None
    tool_uses: int | None = None
    duration_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class RLMInboxMessage:
    id: str
    inbox_class: str
    arrived_at_ms: int
    sender: str | None
    text: str
    meta: dict[str, Any]


@dataclass
class RLMInboxCount:
    count: int
    oldest_arrived_at_ms: int | None
    classes: dict[str, int]


class _RLMInboxNamespace:
    """Programmatic `rlm.inbox.*` bridge matching prime-agent's agent inbox API."""

    def __init__(self, host_request_fn: Any) -> None:
        self._host_request = host_request_fn

    async def read(
        self,
        sender: str | None = None,
        inbox_class: str | None = None,
        since_ms: int | None = None,
        before_ms: int | None = None,
    ) -> list[RLMInboxMessage]:
        resp = await self._host_request(
            {
                "op": "rlm.inbox.read",
                "sender": sender,
                "inbox_class": inbox_class,
                "since_ms": since_ms,
                "before_ms": before_ms,
            }
        )
        return [
            RLMInboxMessage(
                id=str(m["id"]),
                inbox_class=str(m["inbox_class"]),
                arrived_at_ms=int(m["arrived_at_ms"]),
                sender=m.get("sender"),
                text=str(m.get("text", "")),
                meta=dict(m.get("meta") or {}),
            )
            for m in resp.get("messages", [])
        ]

    async def count(self) -> RLMInboxCount:
        resp = await self._host_request({"op": "rlm.inbox.count"})
        oldest = resp.get("oldest_arrived_at_ms")
        return RLMInboxCount(
            count=int(resp.get("count", 0)),
            oldest_arrived_at_ms=int(oldest) if oldest is not None else None,
            classes={str(k): int(v) for k, v in (resp.get("classes") or {}).items()},
        )


class _AgentMessageNamespace:
    """Programmatic `agent_message.*` bridge for parent/child/sibling messaging."""

    def __init__(self, host_request_fn: Any) -> None:
        self._host_request = host_request_fn

    async def send(
        self,
        message: str,
        broadcast_message: str | None = None,
        *,
        receiver_role: str | None = None,
        receiver_name: str | None = None,
    ) -> dict[str, Any]:
        # Support `agent_message.send("all", text)` broadcast shorthand per core.md
        if broadcast_message is not None and message == "all":
            return await self._host_request(
                {
                    "op": "agent_message.send",
                    "message": str(broadcast_message),
                    "receiver_role": "all",
                    "receiver_name": None,
                }
            )
        role = receiver_role or "parent"
        return await self._host_request(
            {
                "op": "agent_message.send",
                "message": str(message),
                "receiver_role": str(role),
                "receiver_name": receiver_name,
            }
        )


class _RLMNamespace:
    """Programmatic `rlm.*` bridge matching prime-agent's subagent & inbox API."""

    def __init__(self, host_request_fn: Any, allow_spawn: bool = True) -> None:
        self._host_request = host_request_fn
        self._allow_spawn = allow_spawn
        self.inbox = _RLMInboxNamespace(host_request_fn)

    async def end_turn(self) -> dict[str, Any]:
        """Sanctioned terminal call: yield control to harness while background children run."""
        return await self._host_request({"op": "rlm.end_turn"})

    async def spawn(
        self,
        prompt: str,
        *,
        name: str,
        model: str | None = None,
        thinking: str | None = None,
        cwd: str | None = None,
        kind: str | None = None,
    ) -> RLMSpawnHandle:
        if not self._allow_spawn:
            raise RuntimeError("rlm.spawn is disabled at this agent depth")
        resp = await self._host_request(
            {
                "op": "rlm.spawn",
                "prompt": prompt,
                "name": name,
                "model": model,
                "thinking": thinking,
                "cwd": cwd,
                "kind": kind,
            }
        )
        return RLMSpawnHandle(
            rlm_child_id=str(resp["rlm_child_id"]),
            name=str(resp["name"]),
            session_dir=pathlib.Path(resp.get("session_dir", ".")),
            model=str(resp.get("model", "inherited")),
        )

    async def spawn_many(
        self,
        specs: list[dict[str, Any]],
        *,
        max_concurrency: int = 8,
    ) -> list[RLMSpawnHandle]:
        if not self._allow_spawn:
            raise RuntimeError("rlm.spawn_many is disabled at this agent depth")
        resp = await self._host_request(
            {
                "op": "rlm.spawn_many",
                "specs": [dict(s) for s in specs],
                "max_concurrency": int(max_concurrency),
            }
        )
        return [
            RLMSpawnHandle(
                rlm_child_id=str(item["rlm_child_id"]),
                name=str(item["name"]),
                session_dir=pathlib.Path(item.get("session_dir", ".")),
                model=str(item.get("model", "inherited")),
            )
            for item in resp.get("handles", [])
        ]

    async def collect(
        self,
        targets: Any = None,
        *,
        timeout_ms: int = 0,
        wait_any: bool = False,
    ) -> list[RLMChildResult]:
        target_names: list[str] | None = None
        if targets is not None:
            if isinstance(targets, (str, RLMSpawnHandle, RLMSubagent)):
                targets = [targets]
            target_names = [
                t.name
                if isinstance(t, RLMSpawnHandle)
                else (t.session_name if isinstance(t, RLMSubagent) else str(t))
                for t in targets
            ]
        resp = await self._host_request(
            {
                "op": "rlm.collect",
                "targets": target_names,
                "timeout_ms": int(timeout_ms),
                "wait_any": bool(wait_any),
            }
        )
        return [
            RLMChildResult(
                rlm_child_id=str(r["rlm_child_id"]),
                session_name=str(r.get("session_name") or r.get("name", "")),
                session_dir=pathlib.Path(r.get("session_dir", ".")),
                status=str(r["status"]),
                settled=bool(r.get("settled", True)),
                answer_text=str(r.get("answer_text", "")),
                answer_preview=str(r.get("answer_preview", "")),
                error=r.get("error"),
                tool_uses=r.get("tool_uses"),
                duration_ms=r.get("duration_ms"),
                input_tokens=r.get("input_tokens"),
                output_tokens=r.get("output_tokens"),
            )
            for r in resp.get("results", [])
        ]

    async def list_subagents(self) -> list[RLMSubagent]:
        resp = await self._host_request({"op": "rlm.list_subagents"})
        return [
            RLMSubagent(
                rlm_child_id=str(s["rlm_child_id"]),
                session_name=str(s.get("session_name") or s.get("name", "")),
                session_dir=pathlib.Path(s.get("session_dir", ".")),
                status=str(s["status"]),
                settled=bool(s.get("settled", False)),
                active_session_id=s.get("active_session_id"),
                session_id=s.get("session_id"),
            )
            for s in resp.get("subagents", [])
        ]

    async def delete_subagent(self, target: str | RLMSpawnHandle | RLMSubagent) -> dict[str, Any]:
        if isinstance(target, RLMSpawnHandle):
            name = target.name
        elif isinstance(target, RLMSubagent):
            name = target.session_name
        else:
            name = str(target)
        return await self._host_request({"op": "rlm.delete_subagent", "target": name})


class _CompactNamespace:
    """Programmatic `compact.*` bridge matching prime-agent's compaction API."""

    def __init__(self, host_request_fn: Any) -> None:
        self._host_request = host_request_fn

    async def run(self, instructions: str | None = None) -> dict[str, Any]:
        return await self._host_request({"op": "compact.run", "instructions": instructions})

    async def status(self) -> dict[str, Any]:
        return await self._host_request({"op": "compact.status"})


class _ReplKernel:
    """Persistent single-loop CPython REPL server over NDJSON."""

    def __init__(
        self,
        *,
        workdir: str,
        inline_cap_chars: int = DEFAULT_INLINE_CAP_CHARS,
        allow_spawn: bool = True,
    ) -> None:
        self.workdir = os.path.realpath(workdir)
        self.inline_cap_chars = inline_cap_chars
        self.allow_spawn = allow_spawn
        self.scope_guard = _ScopeGuard(workdir=self.workdir)
        self._raw_open = builtins.open

        # Dedicated protocol output stream on a dup of original fd 1
        proto_fd = os.dup(1)
        self._proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
        self._proto_lock = threading.Lock()

        # Keep original stdin for reader thread, rebind fd 0 to /dev/null
        stdin_fd = os.dup(0)
        self._proto_in = os.fdopen(stdin_fd, "r", encoding="utf-8", buffering=1)
        devnull_fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull_fd, 0)
        os.close(devnull_fd)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._req_queue: asyncio.Queue[dict[str, Any]] | None = None
        self._pending_host: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._live_bash: list[BashHandle] = []
        self._cell_counter = 0

        self.namespace: dict[str, Any] = {"__name__": "__main__", "__builtins__": builtins}
        self._install_scope_hooks()
        self._populate_namespace()

    def _install_scope_hooks(self) -> None:
        raw_open = self._raw_open
        guard = self.scope_guard

        def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, (str, os.PathLike)):
                if any(ch in mode for ch in ("w", "a", "x", "+")):
                    guard.check_write(file, source="open")
                if "r" in mode or "+" in mode:
                    guard.check_read(file, source="open")
            return raw_open(file, mode, *args, **kwargs)

        builtins.open = guarded_open  # type: ignore[assignment]

    def _populate_namespace(self) -> None:
        def bash_fn(command: str, persistent: bool = False) -> BashHandle:
            self.scope_guard.check_bash_command(command)
            handle = BashHandle(command, self.workdir, persistent=persistent)
            self._live_bash.append(handle)
            return handle

        edit_tool = _EditTool(self.workdir, self.scope_guard, self._raw_open)
        rlm_ns = _RLMNamespace(self.host_request, allow_spawn=self.allow_spawn)
        compact_ns = _CompactNamespace(self.host_request)
        agent_msg_ns = _AgentMessageNamespace(self.host_request)

        self.namespace.update(
            {
                "bash": bash_fn,
                "edit": edit_tool,
                "rlm": rlm_ns,
                "compact": compact_ns,
                "agent_message": agent_msg_ns,
                "asyncio": asyncio,
                "BashHandle": BashHandle,
                "BashResult": BashResult,
                "RLMSpawnHandle": RLMSpawnHandle,
                "RLMSubagent": RLMSubagent,
                "RLMChildResult": RLMChildResult,
                "RLMInboxMessage": RLMInboxMessage,
                "RLMInboxCount": RLMInboxCount,
            }
        )

    def _send(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with self._proto_lock:
            self._proto_out.write(line)
            self._proto_out.flush()

    async def host_request(self, data: dict[str, Any]) -> dict[str, Any]:
        assert self._loop is not None
        req_id = f"hr_{uuid.uuid4().hex[:12]}"
        fut: asyncio.Future[dict[str, Any]] = self._loop.create_future()
        self._pending_host[req_id] = fut
        self._send({"event": "host_request", "id": req_id, "data": data})
        reply = await fut
        if reply.get("status") == "error":
            raise RuntimeError(str(reply.get("error", "host_request failed")))
        return dict(reply.get("result", {}))

    def _reader_thread(self) -> None:
        assert self._loop is not None and self._req_queue is not None
        for raw_line in self._proto_in:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                self._send(
                    {
                        "event": "error",
                        "id": None,
                        "ename": "ProtocolError",
                        "evalue": str(exc),
                        "traceback": [],
                    }
                )
                continue

            req_type = msg.get("type")
            if req_type == "host_reply":
                req_id = str(msg.get("id", ""))
                data = msg.get("data") or {}
                fut = self._pending_host.pop(req_id, None)
                if fut is not None and not fut.done():
                    self._loop.call_soon_threadsafe(fut.set_result, data)
                continue

            self._loop.call_soon_threadsafe(self._req_queue.put_nowait, msg)

        self._loop.call_soon_threadsafe(self._req_queue.put_nowait, {"type": "shutdown"})

    def _cap_and_maybe_spill(self, cell_id: str, text: str) -> tuple[str, bool, str | None]:
        cap = self.inline_cap_chars
        if cap <= 0 or len(text) <= cap:
            return text, False, None
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cell_id)
        spill_path = f"/tmp/repl_out_{safe_id}.txt"
        with self._raw_open(spill_path, "w", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")
        note = (
            f"\n\n... [OUTPUT TRUNCATED: {len(text):,} chars > {cap:,} inline cap. "
            f"Full output saved to {spill_path} for grep/pandas/Python inspection.] ...\n\n"
        )
        budget = max(0, cap - len(note))
        head = int(budget * 0.65)
        tail = max(0, budget - head)
        preview = text[:head] + note + (text[-tail:] if tail > 0 else "")
        return preview[:cap] if len(preview) > cap else preview, True, spill_path

    async def _execute_cell(self, cell_id: str, code: str) -> None:
        self._cell_counter += 1
        filename = f"<cell-{self._cell_counter}>"
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = stdout_buf
        sys.stderr = stderr_buf

        status = "ok"
        result_repr: str | None = None
        ename: str | None = None
        evalue: str | None = None
        tb_lines: list[str] = []
        t0 = time.monotonic()

        try:
            tree = ast.parse(code, filename=filename, mode="exec")
            has_trailing_expr = bool(tree.body) and isinstance(tree.body[-1], ast.Expr)
            if has_trailing_expr:
                last_expr = tree.body[-1]
                assert isinstance(last_expr, ast.Expr)
                tree.body[-1] = ast.Assign(
                    targets=[ast.Name(id="__rlm_last_result__", ctx=ast.Store())],
                    value=last_expr.value,
                )
                ast.fix_missing_locations(tree)

            self.namespace.pop("__rlm_last_result__", None)
            compiled = compile(
                tree,
                filename,
                "exec",
                flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                dont_inherit=True,
            )
            ret = eval(compiled, self.namespace)
            if asyncio.iscoroutine(ret):
                await ret

            if has_trailing_expr and "__rlm_last_result__" in self.namespace:
                val = self.namespace.pop("__rlm_last_result__")
                if val is not None:
                    self.namespace["_"] = val
                    rep = repr(val)
                    if len(rep) > MAX_REPR_CHARS:
                        rep = rep[:MAX_REPR_CHARS] + "\n...[repr truncated]"
                    result_repr = rep
        except BaseException as exc:
            if isinstance(exc, (SystemExit, KeyboardInterrupt)):
                status = "error"
            else:
                status = "error"
            ename = type(exc).__name__
            evalue = str(exc)
            tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        duration_s = time.monotonic() - t0
        stdout_text = stdout_buf.getvalue()
        stderr_text = stderr_buf.getvalue()
        scope_events = self.scope_guard.drain_events()

        # Compose formatted inline output with cap + /tmp spill
        parts: list[str] = []
        if stdout_text:
            parts.append(stdout_text.rstrip("\n"))
        if stderr_text:
            parts.append(f"[stderr]\n{stderr_text.rstrip()}")
        if result_repr is not None:
            parts.append(result_repr)
        if status == "error" and ename is not None:
            tb_str = "".join(tb_lines).rstrip()
            parts.append(tb_str if tb_str else f"{ename}: {evalue}")
        raw_combined = "\n".join(parts) if parts else "(no output)"

        capped_output, dumped, spill_path = self._cap_and_maybe_spill(cell_id, raw_combined)

        if stdout_text:
            self._send({"event": "stdout", "id": cell_id, "text": stdout_text[: self.inline_cap_chars]})
        if stderr_text:
            self._send({"event": "stderr", "id": cell_id, "text": stderr_text[: self.inline_cap_chars]})
        if result_repr is not None:
            self._send({"event": "result", "id": cell_id, "text": result_repr[: self.inline_cap_chars]})
        if status == "error" and ename is not None:
            self._send(
                {
                    "event": "error",
                    "id": cell_id,
                    "ename": ename,
                    "evalue": evalue or "",
                    "traceback": tb_lines,
                }
            )
        self._send(
            {
                "event": "done",
                "id": cell_id,
                "status": status,
                "formatted_output": capped_output,
                "dumped_to_tmp": dumped,
                "spill_path": spill_path,
                "scope_events": scope_events,
                "duration_s": duration_s,
            }
        )

    async def serve(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._req_queue = asyncio.Queue()

        reader = threading.Thread(target=self._reader_thread, daemon=True)
        reader.start()

        self._send(
            {
                "event": "ready",
                "protocol": PROTOCOL_VERSION,
                "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                "workdir": self.workdir,
            }
        )

        while True:
            msg = await self._req_queue.get()
            req_type = msg.get("type")
            req_id = msg.get("id")

            if req_type == "shutdown":
                for bh in self._live_bash:
                    if bh.running:
                        bh.kill()
                if req_id is not None:
                    self._send({"event": "done", "id": req_id, "status": "ok"})
                break
            elif req_type == "configure":
                if "inline_cap_chars" in msg:
                    self.inline_cap_chars = int(msg["inline_cap_chars"])
                if "allow_spawn" in msg:
                    self.allow_spawn = bool(msg["allow_spawn"])
                    self.namespace["rlm"]._allow_spawn = self.allow_spawn
                if "scope" in msg and isinstance(msg["scope"], dict):
                    self.scope_guard.configure(msg["scope"])
                self._send({"event": "done", "id": req_id, "status": "ok"})
            elif req_type == "list_names":
                skip = {
                    "rlm",
                    "compact",
                    "agent_message",
                    "bash",
                    "edit",
                    "asyncio",
                    "BashHandle",
                    "BashResult",
                    "RLMSpawnHandle",
                    "RLMSubagent",
                    "RLMChildResult",
                    "RLMInboxMessage",
                    "RLMInboxCount",
                }
                names = sorted(
                    k for k in self.namespace if not k.startswith("_") and k not in skip
                )
                self._send({"event": "done", "id": req_id, "status": "ok", "names": names})
            elif req_type == "execute":
                await self._execute_cell(str(req_id), str(msg.get("code", "")))
            else:
                self._send(
                    {
                        "event": "error",
                        "id": req_id,
                        "ename": "ProtocolError",
                        "evalue": f"Unknown request type: {req_type!r}",
                        "traceback": [],
                    }
                )
                if req_id is not None:
                    self._send({"event": "done", "id": req_id, "status": "error"})


def main() -> None:
    workdir = os.environ.get("PRIME_REPL_WORKDIR", os.getcwd())
    inline_cap = int(os.environ.get("PRIME_REPL_INLINE_CAP", str(DEFAULT_INLINE_CAP_CHARS)))
    allow_spawn = os.environ.get("PRIME_REPL_ALLOW_SPAWN", "1") != "0"
    os.makedirs(workdir, exist_ok=True)
    os.chdir(workdir)
    kernel = _ReplKernel(
        workdir=workdir,
        inline_cap_chars=inline_cap,
        allow_spawn=allow_spawn,
    )
    asyncio.run(kernel.serve())


if __name__ == "__main__":
    main()
