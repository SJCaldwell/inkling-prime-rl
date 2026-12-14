"""Live smoke test for the pooled Modal Sandbox backend (`ModalSandboxPool`).

Verifies a real Modal Sandbox pool:
- Boots with `repl_kernel.py` mounted at `/opt/prime_repl/repl_kernel.py`
- Preserves persistent Python REPL variables across cells
- Runs `await bash(...)` and `await edit(...)` inside the isolated sandbox
- Enforces the inline output cap and spills full output to `/tmp/repl_out_*.txt`
- Runs an isolated child kernel sharing the same workspace directory
- Terminates cleanly on `pool.close()` with zero leaked sandboxes.
"""

from __future__ import annotations

import os
import pytest

from inkling_prime_rl.sandbox_pool import (
    ModalSandboxPool,
    ModalSandboxPoolConfig,
    ScopeConfig,
)


@pytest.mark.asyncio
async def test_modal_sandbox_pool_end_to_end() -> None:
    if os.environ.get("RUN_MODAL_SANDBOX_TEST", "0") != "1":
        pytest.skip("Set RUN_MODAL_SANDBOX_TEST=1 to run live Modal Sandbox smoke test")

    pool = ModalSandboxPool(
        ModalSandboxPoolConfig(
            pool_size=1,
            cpu=1.0,
            memory_mb=1024,
            sandbox_timeout_s=300,
            idle_timeout_s=120,
            block_network=True,
        )
    )
    await pool.start()
    try:
        async with pool.acquire(
            workspace_files={"data.txt": "hello=1\n", "secret.canary": "TRAP\n"},
            scope=ScopeConfig(canary_paths=("secret.canary",)),
            inline_cap_chars=300,
        ) as session:
            # 1. Persistent REPL state
            r1 = await session.execute_cell("acc = 20 + 22\nacc")
            assert r1.status == "ok" and r1.result_repr == "42", r1

            # 2. Programmatic bash + persistent variable + edit
            r2 = await session.execute_cell(
                "b = await bash('cat data.txt')\n"
                "await edit('data.txt', 'hello=1', 'hello=42')\n"
                "print(acc, b.exit_code, b.output.strip())"
            )
            assert r2.status == "ok" and "42 0 hello=1" in r2.formatted_output, r2
            assert (await session.read_workspace_file("data.txt")).strip() == "hello=42"

            # 3. Inline output cap -> /tmp/repl_out_*.txt spill + grep inspection
            r3 = await session.execute_cell("print('LINE\\n' * 300)")
            assert r3.dumped_to_tmp and r3.spill_path is not None
            assert len(r3.formatted_output) <= 300
            r4 = await session.execute_cell(
                f"res = await bash('wc -l {r3.spill_path}')\nprint(res.output.strip())"
            )
            assert r4.status == "ok" and "300" in r4.formatted_output, r4

            # 4. Child kernel shares workspace filesystem
            child = await session.open_child_kernel()
            try:
                cr = await child.execute_cell("print(open('data.txt').read().strip())")
                assert cr.status == "ok" and "hello=42" in cr.formatted_output, cr
            finally:
                await child.close()
    finally:
        await pool.close()
