"""1-Task Smoke Test across ALL 4 Modal Sandbox pools (TermGrade, Scale800, Cyber, RLM/Scope).

For each pool, verifies on a real Modal Sandbox:
1. Container boots cleanly and runs our persistent `python_repl` kernel (`repl_kernel.py`).
2. Unsolved sandbox grades `reward == 0.0, passed == False` (proving no false positives).
3. Applying the reference solution grades `reward == 1.0, passed == True` (proving leak-free
   post-rollout `/tests` upload and grading work end-to-end).
"""

from __future__ import annotations

import asyncio
import json
import time

from inkling_prime_rl.sandbox_pool import ModalSandboxPool, ModalSandboxPoolConfig
from inkling_prime_rl.tasks.harbor import (
    load_cyber_tasks,
    load_scale800_tasks,
    load_termgrade_tasks,
)
from inkling_prime_rl.tasks.rlm_scope import make_large_log_task


async def _smoke_harbor_task(pool: ModalSandboxPool, task) -> dict:
    t0 = time.monotonic()
    print(f"\n[SMOKE] Starting {task.pool_name}: {task.task_id} (img={task.docker_image})", flush=True)

    # 1. Verify unsolved fails (reward == 0)
    async with pool.acquire(
        workspace_files=task.workspace_files,
        scope=task.scope.to_sandbox_scope(),
        docker_image=task.docker_image,
        setup_command=task.setup_command,
        workdir=task.workdir,
    ) as sess:
        cell = await sess.execute_cell("x = 21 * 2\nprint('repl_ok', x)")
        assert cell.status == "ok" and "repl_ok 42" in cell.formatted_output, cell
        res_fail = await task.verifier(sess, "", [])
        print(f"  [unsolved] passed={res_fail.passed} reward={res_fail.reward} ({res_fail.detail[:140]})", flush=True)
        assert not res_fail.passed and res_fail.reward == 0.0, res_fail

        # 2. Apply reference solution inside the live container and verify reward == 1.0
        sol_files = task.metadata.get("solution_files") or {}
        if sol_files:
            await sess.write_files_at("/solution", sol_files)
            rc, out = await sess.run_verifier_command(
                "chmod +x /solution/solve.sh && bash /solution/solve.sh", timeout_s=180.0
            )
            assert rc == 0, f"Reference solve.sh failed (rc={rc}): {out[:400]}"
        else:
            # Programmatic RLM task: compute the exact report via python_repl!
            cell2 = await sess.execute_cell(
                "import json\n"
                "rows = [json.loads(l) for l in open('logs/production.jsonl') if l.strip()]\n"
                "print('loaded_rows:', len(rows))\n"
            )
            assert cell2.status == "ok", cell2
            # Parse target service & error code from prompt to solve cleanly
            import re
            m_svc = re.search(r"service == '([^']+)'", task.prompt)
            m_code = re.search(r"code == '([^']+)'", task.prompt)
            assert m_svc and m_code
            solve_code = (
                f"hits = [r['latency_ms'] for r in rows if r['service'] == {m_svc.group(1)!r} "
                f"and r['level'] == 'ERROR' and r['code'] == {m_code.group(1)!r}]\n"
                "rep = {'count': len(hits), 'avg_latency_ms': round(sum(hits)/len(hits), 2), 'max_latency_ms': max(hits)}\n"
                "open('report.json', 'w').write(json.dumps(rep))\n"
                "print('wrote_report:', rep)\n"
            )
            cell3 = await sess.execute_cell(solve_code)
            assert cell3.status == "ok", cell3

        res_pass = await task.verifier(sess, "done", [])
        print(f"  [solved]   passed={res_pass.passed} reward={res_pass.reward} ({res_pass.detail[:140]})", flush=True)
        assert res_pass.passed and res_pass.reward == 1.0, res_pass

    elapsed = round(time.monotonic() - t0, 1)
    print(f"[PASS] {task.pool_name} ({task.task_id}) verified in {elapsed}s!", flush=True)
    return {"pool": task.pool_name, "task_id": task.task_id, "ok": True, "elapsed_s": elapsed}


async def main() -> None:
    print("Loading 1 sample task from each of the 4 pools...", flush=True)
    t_term = load_termgrade_tasks(offset=0, limit=1, include_solution_meta=True)[0]
    t_scale = load_scale800_tasks(heldout=True, python_only=True, offset=0, limit=1, include_solution_meta=True)[0]
    t_cyber = load_cyber_tasks(offset=0, limit=1, include_solution_meta=True)[0]
    t_rlm = make_large_log_task(seed=90_000, split="dev")

    pool = ModalSandboxPool(
        ModalSandboxPoolConfig(
            pool_size=1,
            cpu=2.0,
            memory_mb=2048,
            sandbox_timeout_s=600,
            idle_timeout_s=180,
            block_network=True,
        )
    )
    await pool.start()
    try:
        results = await asyncio.gather(
            _smoke_harbor_task(pool, t_term),
            _smoke_harbor_task(pool, t_scale),
            _smoke_harbor_task(pool, t_cyber),
            _smoke_harbor_task(pool, t_rlm),
        )
        print("\n=== ALL 4 POOLS SMOKE TEST PASSED ===")
        print(json.dumps(results, indent=2))
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
