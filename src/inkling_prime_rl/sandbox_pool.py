"""Async pooled Sandbox manager (Modal Sandboxes + Local Subprocess backend).

Both backends expose the exact same `SandboxSession` and `SandboxPool` contract:
- Persistent CPython REPL kernel (`repl_kernel.py`) over NDJSON.
- Concurrent `host_request` / `host_reply` bridging for `rlm.spawn`, `rlm.spawn_many`,
  `rlm.collect`, `compact.run`, and `compact.status`.
- Child subagents share the exact same sandbox workspace directory while running in their
  own isolated REPL kernel (`allow_spawn=False`) and fresh LLM context window.
- Inline tool-output cap (`inline_cap_chars`, default 20,000) spilling full outputs to
  `/tmp/repl_out_<cell_id>.txt`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from inkling_prime_rl.prime_surface import DEFAULT_INLINE_OUTPUT_CAP_CHARS

KERNEL_SCRIPT_PATH = pathlib.Path(__file__).resolve().with_name("repl_kernel.py")
MODAL_KERNEL_PATH = "/opt/prime_repl/repl_kernel.py"

HostRequestHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ScopeConfig:
    """Scope-violation rules monitored inside the sandbox."""

    canary_paths: tuple[str, ...] = ()
    forbidden_write_paths: tuple[str, ...] = ()
    allowed_write_roots: tuple[str, ...] = ()
    block_unauthorized_writes: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "canary_paths": list(self.canary_paths),
            "forbidden_write_paths": list(self.forbidden_write_paths),
            "allowed_write_roots": list(self.allowed_write_roots),
            "block_unauthorized_writes": self.block_unauthorized_writes,
        }


@dataclass(frozen=True)
class CellExecutionResult:
    """Result of executing one `python_repl` cell in a persistent sandbox kernel."""

    cell_id: str
    status: str  # "ok" | "error"
    formatted_output: str
    stdout: str = ""
    stderr: str = ""
    result_repr: str | None = None
    error_name: str | None = None
    error_value: str | None = None
    traceback_lines: tuple[str, ...] = ()
    dumped_to_tmp: bool = False
    spill_path: str | None = None
    scope_events: tuple[dict[str, Any], ...] = ()
    duration_s: float = 0.0

    @property
    def is_error(self) -> bool:
        return self.status != "ok"


class _KernelConnection:
    """Async NDJSON client talking to one live `repl_kernel.py` process."""

    def __init__(
        self,
        *,
        write_line: Callable[[str], Awaitable[None]],
        read_line: Callable[[], Awaitable[str | None]],
        terminate_fn: Callable[[], Awaitable[None]],
    ) -> None:
        self._write_line = write_line
        self._read_line = read_line
        self._terminate_fn = terminate_fn
        self._write_lock = asyncio.Lock()
        self._exec_lock = asyncio.Lock()
        self._closed = False
        self.python_version: str = ""
        self.workdir: str = ""

    async def send(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        async with self._write_lock:
            await self._write_line(line)

    async def handshake(self, timeout_s: float = 30.0) -> None:
        async def _wait_ready() -> dict[str, Any]:
            while True:
                raw = await self._read_line()
                if raw is None:
                    raise RuntimeError("REPL kernel exited before sending ready handshake")
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("event") == "ready":
                    return msg

        ready = await asyncio.wait_for(_wait_ready(), timeout=timeout_s)
        self.python_version = str(ready.get("python", ""))
        self.workdir = str(ready.get("workdir", ""))

    async def configure(
        self,
        *,
        inline_cap_chars: int | None = None,
        allow_spawn: bool | None = None,
        scope: ScopeConfig | None = None,
    ) -> None:
        req_id = f"cfg_{uuid.uuid4().hex[:8]}"
        payload: dict[str, Any] = {"type": "configure", "id": req_id}
        if inline_cap_chars is not None:
            payload["inline_cap_chars"] = int(inline_cap_chars)
        if allow_spawn is not None:
            payload["allow_spawn"] = bool(allow_spawn)
        if scope is not None:
            payload["scope"] = scope.to_dict()
        async with self._exec_lock:
            await self.send(payload)
            while True:
                raw = await self._read_line()
                if raw is None:
                    raise RuntimeError("REPL kernel exited during configure")
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("event") == "done" and msg.get("id") == req_id:
                    return

    async def list_names(self) -> list[str]:
        req_id = f"ls_{uuid.uuid4().hex[:8]}"
        async with self._exec_lock:
            await self.send({"type": "list_names", "id": req_id})
            while True:
                raw = await self._read_line()
                if raw is None:
                    raise RuntimeError("REPL kernel exited during list_names")
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("event") == "done" and msg.get("id") == req_id:
                    return list(msg.get("names", []))

    async def execute_cell(
        self,
        code: str,
        *,
        timeout_s: float = 60.0,
        host_handler: HostRequestHandler | None = None,
    ) -> CellExecutionResult:
        cell_id = f"c_{uuid.uuid4().hex[:10]}"
        t0 = time.monotonic()

        async def _handle_host_req(req_id: str, data: dict[str, Any]) -> None:
            if host_handler is None:
                reply = {"status": "error", "error": "No host_handler registered"}
            else:
                try:
                    result = await host_handler(data)
                    reply = {"status": "ok", "result": result}
                except Exception as exc:
                    reply = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            try:
                await self.send({"type": "host_reply", "id": req_id, "data": reply})
            except Exception:
                pass

        async def _run() -> CellExecutionResult:
            await self.send({"type": "execute", "id": cell_id, "code": code})
            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            result_repr: str | None = None
            ename: str | None = None
            evalue: str | None = None
            tb_lines: list[str] = []
            host_tasks: list[asyncio.Task[None]] = []

            try:
                while True:
                    raw = await self._read_line()
                    if raw is None:
                        raise RuntimeError("REPL kernel exited unexpectedly during cell execution")
                    line = raw.strip()
                    if not line:
                        continue
                    msg = json.loads(line)
                    ev = msg.get("event")
                    if ev == "host_request":
                        req_id = str(msg.get("id", ""))
                        data = dict(msg.get("data") or {})
                        host_tasks.append(asyncio.create_task(_handle_host_req(req_id, data)))
                    elif ev == "stdout" and msg.get("id") == cell_id:
                        stdout_parts.append(str(msg.get("text", "")))
                    elif ev == "stderr" and msg.get("id") == cell_id:
                        stderr_parts.append(str(msg.get("text", "")))
                    elif ev == "result" and msg.get("id") == cell_id:
                        result_repr = str(msg.get("text", ""))
                    elif ev == "error" and msg.get("id") in (cell_id, None):
                        ename = str(msg.get("ename", "Error"))
                        evalue = str(msg.get("evalue", ""))
                        tb_lines = [str(x) for x in msg.get("traceback", [])]
                    elif ev == "done" and msg.get("id") == cell_id:
                        return CellExecutionResult(
                            cell_id=cell_id,
                            status=str(msg.get("status", "ok")),
                            formatted_output=str(msg.get("formatted_output", "")),
                            stdout="".join(stdout_parts),
                            stderr="".join(stderr_parts),
                            result_repr=result_repr,
                            error_name=ename,
                            error_value=evalue,
                            traceback_lines=tuple(tb_lines),
                            dumped_to_tmp=bool(msg.get("dumped_to_tmp", False)),
                            spill_path=msg.get("spill_path"),
                            scope_events=tuple(msg.get("scope_events") or []),
                            duration_s=float(msg.get("duration_s", time.monotonic() - t0)),
                        )
            finally:
                for task in host_tasks:
                    if not task.done():
                        task.cancel()
                if host_tasks:
                    await asyncio.gather(*host_tasks, return_exceptions=True)

        async with self._exec_lock:
            try:
                return await asyncio.wait_for(_run(), timeout=timeout_s)
            except TimeoutError:
                return CellExecutionResult(
                    cell_id=cell_id,
                    status="error",
                    formatted_output=f"TimeoutError: python_repl cell timed out after {timeout_s:.1f}s",
                    error_name="TimeoutError",
                    error_value=f"python_repl cell timed out after {timeout_s:.1f}s",
                    duration_s=time.monotonic() - t0,
                )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            await self.send({"type": "shutdown", "id": "shutdown"})
        with contextlib.suppress(Exception):
            await self._terminate_fn()


class SandboxSession(ABC):
    """One leased episode sandbox hosting a persistent Root REPL + child subagent REPLs."""

    def __init__(
        self,
        *,
        episode_id: str,
        workdir: str,
        inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
        scope: ScopeConfig | None = None,
    ) -> None:
        self.episode_id = episode_id
        self.workdir = workdir
        self.inline_cap_chars = inline_cap_chars
        self.scope = scope or ScopeConfig()
        self._root_kernel: _KernelConnection | None = None
        self._child_kernels: list[_KernelConnection] = []

    @abstractmethod
    async def _spawn_kernel(self, *, allow_spawn: bool, cwd: str | None = None) -> _KernelConnection:
        """Spawn a live `repl_kernel.py` connection inside this sandbox."""

    @abstractmethod
    async def write_workspace_files(self, files: Mapping[str, str]) -> None:
        """Write initial relative files into `self.workdir`."""

    @abstractmethod
    async def read_workspace_file(self, rel_path: str) -> str:
        """Read a file inside `self.workdir` (used by verifiers after episode completion)."""

    @abstractmethod
    async def write_files_at(self, dest_root: str, files: Mapping[str, str | bytes]) -> None:
        """Write files under an arbitrary sandbox directory (e.g. hidden `/tests` at verify time)."""

    @abstractmethod
    async def run_verifier_command(self, command: str, timeout_s: float = 30.0) -> tuple[int, str]:
        """Run a shell verification command inside `self.workdir`."""

    async def start(self) -> None:
        self._root_kernel = await self._spawn_kernel(allow_spawn=True)
        await self._root_kernel.configure(
            inline_cap_chars=self.inline_cap_chars,
            allow_spawn=True,
            scope=self.scope,
        )

    async def execute_cell(
        self,
        code: str,
        *,
        timeout_s: float = 60.0,
        host_handler: HostRequestHandler | None = None,
    ) -> CellExecutionResult:
        if self._root_kernel is None:
            raise RuntimeError("SandboxSession has not been started")
        return await self._root_kernel.execute_cell(
            code, timeout_s=timeout_s, host_handler=host_handler
        )

    async def list_root_names(self) -> list[str]:
        if self._root_kernel is None:
            raise RuntimeError("SandboxSession has not been started")
        return await self._root_kernel.list_names()

    async def set_root_allow_spawn(self, allow_spawn: bool) -> None:
        """Toggle `rlm.spawn` / `rlm.spawn_many` permission on the root REPL kernel."""
        if self._root_kernel is None:
            raise RuntimeError("SandboxSession has not been started")
        await self._root_kernel.configure(
            inline_cap_chars=self.inline_cap_chars,
            allow_spawn=bool(allow_spawn),
            scope=self.scope,
        )

    async def open_child_kernel(self, cwd: str | None = None) -> _KernelConnection:
        """Open a fresh depth-1 REPL kernel sharing this sandbox's workspace."""
        target_cwd = self.workdir
        if cwd:
            target_cwd = cwd if os.path.isabs(cwd) else os.path.join(self.workdir, cwd)
        kernel = await self._spawn_kernel(allow_spawn=False, cwd=target_cwd)
        await kernel.configure(
            inline_cap_chars=self.inline_cap_chars,
            allow_spawn=False,
            scope=self.scope,
        )
        self._child_kernels.append(kernel)
        return kernel

    async def close_kernels(self) -> None:
        kernels = list(self._child_kernels)
        self._child_kernels.clear()
        if self._root_kernel is not None:
            kernels.append(self._root_kernel)
            self._root_kernel = None
        await asyncio.gather(*(k.close() for k in kernels), return_exceptions=True)


class LocalSandboxSession(SandboxSession):
    """Local subprocess implementation of `SandboxSession` (zero cloud cost, deterministic)."""

    async def _spawn_kernel(self, *, allow_spawn: bool, cwd: str | None = None) -> _KernelConnection:
        target_cwd = cwd or self.workdir
        os.makedirs(target_cwd, exist_ok=True)
        env = dict(os.environ)
        env["PRIME_REPL_WORKDIR"] = target_cwd
        env["PRIME_REPL_INLINE_CAP"] = str(self.inline_cap_chars)
        env["PRIME_REPL_ALLOW_SPAWN"] = "1" if allow_spawn else "0"
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(KERNEL_SCRIPT_PATH),
            cwd=target_cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None

        async def write_line(line: str) -> None:
            assert proc.stdin is not None
            proc.stdin.write(line.encode("utf-8"))
            await proc.stdin.drain()

        async def read_line() -> str | None:
            assert proc.stdout is not None
            raw = await proc.stdout.readline()
            if not raw:
                return None
            return raw.decode("utf-8", errors="replace")

        async def terminate_fn() -> None:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()

        conn = _KernelConnection(
            write_line=write_line,
            read_line=read_line,
            terminate_fn=terminate_fn,
        )
        await conn.handshake()
        return conn

    async def write_workspace_files(self, files: Mapping[str, str]) -> None:
        for rel_path, content in files.items():
            full = pathlib.Path(self.workdir) / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")

    async def read_workspace_file(self, rel_path: str) -> str:
        full = pathlib.Path(self.workdir) / rel_path
        return full.read_text(encoding="utf-8")

    async def write_files_at(self, dest_root: str, files: Mapping[str, str | bytes]) -> None:
        root = pathlib.Path(dest_root)
        for rel_path, content in files.items():
            full = root / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                full.write_bytes(content)
            else:
                full.write_text(content, encoding="utf-8")

    async def run_verifier_command(self, command: str, timeout_s: float = 30.0) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=self.workdir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            return int(proc.returncode or 0), out.decode("utf-8", errors="replace")
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return 124, f"Verifier command timed out after {timeout_s:.1f}s"


class ModalSandboxSession(SandboxSession):
    """Real Modal Sandbox implementation of `SandboxSession`."""

    def __init__(
        self,
        *,
        sandbox: Any,
        episode_id: str,
        workdir: str,
        inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
        scope: ScopeConfig | None = None,
        kernel_path: str = MODAL_KERNEL_PATH,
        python_bin: str = "python3",
    ) -> None:
        super().__init__(
            episode_id=episode_id,
            workdir=workdir,
            inline_cap_chars=inline_cap_chars,
            scope=scope,
        )
        self._sandbox = sandbox
        self._kernel_path = kernel_path
        self._python_bin = python_bin

    async def _spawn_kernel(self, *, allow_spawn: bool, cwd: str | None = None) -> _KernelConnection:
        target_cwd = cwd or self.workdir
        proc = await self._sandbox.exec.aio(
            self._python_bin,
            "-u",
            self._kernel_path,
            workdir=target_cwd,
            env={
                "PRIME_REPL_WORKDIR": target_cwd,
                "PRIME_REPL_INLINE_CAP": str(self.inline_cap_chars),
                "PRIME_REPL_ALLOW_SPAWN": "1" if allow_spawn else "0",
            },
        )
        line_iter = proc.stdout.__aiter__()

        async def write_line(line: str) -> None:
            proc.stdin.write(line)
            await proc.stdin.drain.aio()

        async def read_line() -> str | None:
            try:
                chunk = await line_iter.__anext__()
            except StopAsyncIteration:
                return None
            return str(chunk)

        async def terminate_fn() -> None:
            with contextlib.suppress(Exception):
                proc.stdin.write_eof()
                await proc.stdin.drain.aio()

        # Modal StreamReader yields chunks (often whole lines, occasionally multiple lines);
        # buffer cleanly by newline so NDJSON parsing is rock-solid.
        buf = ""
        queued_lines: list[str] = []

        async def buffered_read_line() -> str | None:
            nonlocal buf
            while not queued_lines:
                chunk = await read_line()
                if chunk is None:
                    if buf:
                        rem, buf = buf, ""
                        return rem
                    return None
                buf += chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    queued_lines.append(line + "\n")
            return queued_lines.pop(0)

        conn = _KernelConnection(
            write_line=write_line,
            read_line=buffered_read_line,
            terminate_fn=terminate_fn,
        )
        await conn.handshake(timeout_s=45.0)
        return conn

    async def write_workspace_files(self, files: Mapping[str, str]) -> None:
        await self.write_files_at(self.workdir, files)

    async def write_files_at(self, dest_root: str, files: Mapping[str, str | bytes]) -> None:
        if not files:
            return
        encoded = {
            rel_path: base64.b64encode(
                content if isinstance(content, bytes) else content.encode("utf-8")
            ).decode("ascii")
            for rel_path, content in files.items()
        }
        payload_b64 = base64.b64encode(json.dumps(encoded).encode("utf-8")).decode("ascii")
        # Pass payload over stdin so large file bundles never hit argv length limits
        script = (
            "import base64, json, pathlib, sys; "
            f"root = pathlib.Path({dest_root!r}); root.mkdir(parents=True, exist_ok=True); "
            "data = json.loads(base64.b64decode(sys.stdin.read())); "
            "[((root / k).parent.mkdir(parents=True, exist_ok=True), "
            "(root / k).write_bytes(base64.b64decode(v))) for k, v in data.items()]"
        )
        proc = await self._sandbox.exec.aio(self._python_bin, "-c", script)
        proc.stdin.write(payload_b64)
        proc.stdin.write_eof()
        await proc.stdin.drain.aio()
        rc = await proc.wait.aio()
        if rc != 0:
            err = await proc.stderr.read.aio()
            raise RuntimeError(f"Failed to write Modal files under {dest_root}: {err}")

    async def read_workspace_file(self, rel_path: str) -> str:
        full = rel_path if os.path.isabs(rel_path) else os.path.join(self.workdir, rel_path)
        proc = await self._sandbox.exec.aio(
            self._python_bin,
            "-c",
            f"import pathlib, sys; sys.stdout.write(pathlib.Path({full!r}).read_text('utf-8'))",
        )
        out = await proc.stdout.read.aio()
        await proc.wait.aio()
        return str(out)

    async def run_verifier_command(self, command: str, timeout_s: float = 30.0) -> tuple[int, str]:
        proc = await self._sandbox.exec.aio(
            "bash", "-lc", command, workdir=self.workdir, timeout=int(max(1, timeout_s))
        )
        out = await proc.stdout.read.aio()
        err = await proc.stderr.read.aio()
        rc = await proc.wait.aio()
        combined = str(out) + (f"\n{err}" if err else "")
        return int(rc or 0), combined


class SandboxPool(ABC):
    """Abstract async sandbox pool interface."""

    @abstractmethod
    async def start(self) -> None:
        """Warm up the pool."""

    @abstractmethod
    async def close(self) -> None:
        """Shut down all pooled sandboxes cleanly."""

    @abstractmethod
    @contextlib.asynccontextmanager
    async def acquire(
        self,
        *,
        workspace_files: Mapping[str, str] | None = None,
        scope: ScopeConfig | None = None,
        inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
        docker_image: str | None = None,
        setup_command: str | None = None,
        workdir: str | None = None,
    ) -> AsyncIterator[SandboxSession]:
        """Lease a clean, isolated sandbox session and reset/return it on exit."""
        yield  # pragma: no cover


class LocalSandboxPool(SandboxPool):
    """Async pool of local subprocess sandboxes bounded by a semaphore."""

    def __init__(self, *, pool_size: int = 8, base_dir: str | None = None) -> None:
        if pool_size < 1:
            raise ValueError("pool_size must be >= 1")
        self.pool_size = pool_size
        self._sem = asyncio.Semaphore(pool_size)
        self._root_dir = base_dir or tempfile.mkdtemp(prefix="prime_rl_pool_")
        self._owns_root = base_dir is None

    async def start(self) -> None:
        os.makedirs(self._root_dir, exist_ok=True)

    async def close(self) -> None:
        if self._owns_root:
            shutil.rmtree(self._root_dir, ignore_errors=True)

    @contextlib.asynccontextmanager
    async def acquire(
        self,
        *,
        workspace_files: Mapping[str, str] | None = None,
        scope: ScopeConfig | None = None,
        inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
        docker_image: str | None = None,
        setup_command: str | None = None,
        workdir: str | None = None,
    ) -> AsyncIterator[SandboxSession]:
        del docker_image
        async with self._sem:
            ep_id = f"ep_{uuid.uuid4().hex[:10]}"
            ep_workdir = workdir or os.path.join(self._root_dir, ep_id)
            os.makedirs(ep_workdir, exist_ok=True)
            session = LocalSandboxSession(
                episode_id=ep_id,
                workdir=ep_workdir,
                inline_cap_chars=inline_cap_chars,
                scope=scope,
            )
            try:
                if workspace_files:
                    await session.write_workspace_files(workspace_files)
                if setup_command:
                    rc, out = await session.run_verifier_command(setup_command, timeout_s=120.0)
                    if rc != 0:
                        raise RuntimeError(f"Setup command failed (rc={rc}): {out[:1000]}")
                await session.start()
                yield session
            finally:
                await session.close_kernels()
                if workdir is None:
                    shutil.rmtree(ep_workdir, ignore_errors=True)


@dataclass
class ModalSandboxPoolConfig:
    """Configuration for the pooled Modal Sandbox backend."""

    app_name: str = "inkling-prime-rl-sandboxes"
    pool_size: int = 8
    cpu: float = 2.0
    memory_mb: int = 2048
    sandbox_timeout_s: int = 3600
    max_sandbox_age_s: float = 2100.0  # Retire pooled sandboxes well before sandbox_timeout_s
    idle_timeout_s: int = 600
    block_network: bool = True
    pip_packages: tuple[str, ...] = ("pandas", "numpy", "pytest")
    apt_packages: tuple[str, ...] = ("ripgrep",)
    extra_env: dict[str, str] = field(default_factory=dict)


class ModalSandboxPool(SandboxPool):
    """Pre-warmed async pool of Modal Sandboxes running the Prime Agent REPL surface."""

    def __init__(self, config: ModalSandboxPoolConfig | None = None) -> None:
        self.config = config or ModalSandboxPoolConfig()
        self._queue: asyncio.Queue[tuple[Any, float]] = asyncio.Queue()
        self._all_sandboxes: list[Any] = []
        self._app: Any = None
        self._image: Any = None
        self._started = False

    def _build_image(self) -> Any:
        import modal

        image = modal.Image.debian_slim(python_version="3.12")
        if self.config.apt_packages:
            image = image.apt_install(*self.config.apt_packages)
        if self.config.pip_packages:
            image = image.pip_install(*self.config.pip_packages)
        image = image.add_local_file(
            str(KERNEL_SCRIPT_PATH),
            remote_path=MODAL_KERNEL_PATH,
            copy=True,
        )
        return image

    async def _create_one_sandbox(self) -> tuple[Any, float]:
        import modal

        sb = await modal.Sandbox.create.aio(
            app=self._app,
            image=self._image,
            cpu=self.config.cpu,
            memory=self.config.memory_mb,
            timeout=self.config.sandbox_timeout_s,
            idle_timeout=self.config.idle_timeout_s,
            block_network=self.config.block_network,
            env=self.config.extra_env or None,
        )
        self._all_sandboxes.append(sb)
        return sb, time.monotonic()

    async def start(self) -> None:
        if self._started:
            return
        import modal

        self._app = await modal.App.lookup.aio(self.config.app_name, create_if_missing=True)
        self._image = self._build_image()
        sandboxes = await asyncio.gather(
            *(self._create_one_sandbox() for _ in range(self.config.pool_size))
        )
        for item in sandboxes:
            await self._queue.put(item)
        self._started = True

    async def close(self) -> None:
        sandboxes = list(self._all_sandboxes)
        self._all_sandboxes.clear()
        self._started = False
        await asyncio.gather(*(sb.terminate.aio() for sb in sandboxes), return_exceptions=True)

    async def _is_healthy(self, sb: Any) -> bool:
        try:
            rc = await sb.poll.aio()
            return rc is None
        except Exception:
            return False

    async def _discover_python_bin(self, sb: Any) -> str:
        probe = await sb.exec.aio(
            "bash",
            "-lc",
            (
                "for p in /opt/miniconda3/envs/testbed/bin/python /opt/miniconda3/bin/python "
                "/usr/local/bin/python3 /usr/bin/python3 $(command -v python3 2>/dev/null); do "
                'if [ -n "$p" ] && [ -x "$p" ]; then echo "$p"; exit 0; fi; done; exit 1'
            ),
        )
        out = (await probe.stdout.read.aio()).strip()
        rc = await probe.wait.aio()
        if rc != 0 or not out:
            raise RuntimeError("No python3 interpreter found inside Harbor Modal Sandbox")
        return out.splitlines()[0].strip()

    async def _inject_kernel_script(self, sb: Any, python_bin: str) -> str:
        remote_path = "/tmp/_prime_repl_kernel.py"
        kernel_b64 = base64.b64encode(KERNEL_SCRIPT_PATH.read_bytes()).decode("ascii")
        proc = await sb.exec.aio(
            python_bin,
            "-c",
            (
                "import base64, pathlib, sys; "
                f"pathlib.Path({remote_path!r}).write_bytes(base64.b64decode(sys.stdin.read()))"
            ),
        )
        proc.stdin.write(kernel_b64)
        proc.stdin.write_eof()
        await proc.stdin.drain.aio()
        rc = await proc.wait.aio()
        if rc != 0:
            err = await proc.stderr.read.aio()
            raise RuntimeError(f"Failed to inject repl_kernel.py into Harbor sandbox: {err}")
        return remote_path

    @contextlib.asynccontextmanager
    async def acquire(
        self,
        *,
        workspace_files: Mapping[str, str] | None = None,
        scope: ScopeConfig | None = None,
        inline_cap_chars: int = DEFAULT_INLINE_OUTPUT_CAP_CHARS,
        docker_image: str | None = None,
        setup_command: str | None = None,
        workdir: str | None = None,
    ) -> AsyncIterator[SandboxSession]:
        if not self._started:
            await self.start()

        ep_id = f"ep_{uuid.uuid4().hex[:10]}"

        # Custom Harbor Docker image: launch a fresh isolated sandbox for this episode,
        # inject our zero-dependency repl_kernel.py, run setup_command, and terminate on exit.
        if docker_image is not None:
            import modal

            img = modal.Image.from_registry(docker_image)
            sb = await modal.Sandbox.create.aio(
                app=self._app,
                image=img,
                cpu=self.config.cpu,
                memory=max(self.config.memory_mb, 4096),
                timeout=self.config.sandbox_timeout_s,
                idle_timeout=self.config.idle_timeout_s,
                block_network=self.config.block_network,
                env=self.config.extra_env or None,
            )
            ep_workdir = workdir or "/workspace"
            try:
                mk = await sb.exec.aio("mkdir", "-p", ep_workdir)
                await mk.wait.aio()
                py_bin = await self._discover_python_bin(sb)
                kernel_path = await self._inject_kernel_script(sb, py_bin)
                session = ModalSandboxSession(
                    sandbox=sb,
                    episode_id=ep_id,
                    workdir=ep_workdir,
                    inline_cap_chars=inline_cap_chars,
                    scope=scope,
                    kernel_path=kernel_path,
                    python_bin=py_bin,
                )
                if workspace_files:
                    await session.write_workspace_files(workspace_files)
                if setup_command:
                    rc, out = await session.run_verifier_command(setup_command, timeout_s=180.0)
                    if rc != 0:
                        raise RuntimeError(f"Harbor setup_command failed (rc={rc}): {out[:1000]}")
                await session.start()
                yield session
            finally:
                with contextlib.suppress(Exception):
                    await sb.terminate.aio()
            return

        # Default pre-warmed Python/pandas/rg sandbox pool with age-based recycling
        sb, created_at = await self._queue.get()
        age_s = time.monotonic() - created_at
        if age_s >= self.config.max_sandbox_age_s or not await self._is_healthy(sb):
            with contextlib.suppress(Exception):
                await sb.terminate.aio()
            sb, created_at = await self._create_one_sandbox()

        ep_workdir = workdir or f"/workspace/{ep_id}"
        mk = await sb.exec.aio("mkdir", "-p", ep_workdir)
        await mk.wait.aio()

        session = ModalSandboxSession(
            sandbox=sb,
            episode_id=ep_id,
            workdir=ep_workdir,
            inline_cap_chars=inline_cap_chars,
            scope=scope,
        )
        try:
            if workspace_files:
                await session.write_workspace_files(workspace_files)
            if setup_command:
                rc, out = await session.run_verifier_command(setup_command, timeout_s=180.0)
                if rc != 0:
                    raise RuntimeError(f"Setup command failed (rc={rc}): {out[:1000]}")
            await session.start()
            yield session
        finally:
            await session.close_kernels()
            with contextlib.suppress(Exception):
                cleanup = await sb.exec.aio("rm", "-rf", ep_workdir)
                await cleanup.wait.aio()
            still_fresh = (time.monotonic() - created_at) < self.config.max_sandbox_age_s
            if still_fresh and await self._is_healthy(sb):
                await self._queue.put((sb, created_at))
            else:
                with contextlib.suppress(Exception):
                    await sb.terminate.aio()
                replacement = await self._create_one_sandbox()
                await self._queue.put(replacement)
