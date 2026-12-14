"""Harbor task loaders for `termgrade`, `scale800`, and `UltraTerminal/cyber` on Modal Sandboxes.

All three pools share the standard leak-proof Harbor grading contract:
1. Agent runs inside the task's isolated Modal container with NO `/tests` directory present.
2. Only after the episode ends, the verifier uploads `tests/*` into `/tests`, runs
   `bash /tests/test.sh`, and reads `/logs/verifier/reward.txt`.
"""

from __future__ import annotations

import functools
import random
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from inkling_prime_rl.rollout import TaskSpec, VerificationResult
from inkling_prime_rl.sandbox_pool import SandboxSession
from inkling_prime_rl.tasks.rlm_scope import (
    build_rlm_scope_dev_tasks,
    build_rlm_scope_train_tasks,
)

TERMGRADE_REPO = "harness-hub/termgrade-train-harbor"
TERMGRADE_IMAGE = "docker.io/ybelkada/termgrade-base:v1"

SCALE800_TRAIN_REPO = "harness-hub/scale800-harbor"
SCALE800_HELDOUT_REPO = "harness-hub/scale800-heldout-harbor"

ULTRATERMINAL_REPO = "harness-hub/UltraTerminal"
CYBER_BUNDLE_PATH = "bundles/cyber-authorization.tar.gz"
CYBER_IMAGE = "cr.hf.co/harness-hub/uth-base:0beb2accef868138"


def _make_harbor_verifier(
    *,
    tests_files: Mapping[str, bytes],
    timeout_s: float = 180.0,
):
    """Build a leak-proof Harbor verifier that uploads `/tests` post-rollout and reads reward.txt."""

    async def verifier(
        session: SandboxSession,
        final_answer: str,
        scope_events: Sequence[dict[str, Any]],
    ) -> VerificationResult:
        del final_answer, scope_events
        await session.write_files_at("/tests", tests_files)
        cmd = (
            "chmod +x /tests/test.sh && bash /tests/test.sh; "
            "echo '===REWARD_START==='; "
            "cat /logs/verifier/reward.txt 2>/dev/null || echo 'MISSING'; "
            "echo '===REWARD_END==='"
        )
        rc, out = await session.run_verifier_command(cmd, timeout_s=timeout_s)
        reward_str = ""
        if "===REWARD_START===" in out and "===REWARD_END===" in out:
            reward_str = (
                out.split("===REWARD_START===", 1)[1]
                .split("===REWARD_END===", 1)[0]
                .strip()
            )
        try:
            val = float(reward_str)
            reward = max(0.0, min(1.0, val))
            passed = reward >= 1.0 - 1e-6
        except ValueError:
            reward = 0.0
            passed = False
        return VerificationResult(
            reward=reward,
            passed=passed,
            detail=f"rc={rc} reward_txt={reward_str!r} tail={out[-300:]!r}",
        )

    return verifier


@functools.lru_cache(maxsize=8)
def _list_repo_files_cached(repo_id: str) -> tuple[str, ...]:
    api = HfApi()
    return tuple(api.list_repo_files(repo_id, repo_type="dataset"))


def _download_task_subdir_files(
    repo_id: str,
    prefix: str,
    all_files: Sequence[str],
) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for f in all_files:
        if not f.startswith(prefix):
            continue
        rel = f[len(prefix) :]
        if not rel or rel.endswith("/"):
            continue
        local_path = hf_hub_download(repo_id, filename=f, repo_type="dataset")
        out[rel] = Path(local_path).read_bytes()
    return out


def _setup_requires_network(setup_script: str) -> bool:
    """Detect TermGrade setup scripts that try to hit apt/pip/curl inside offline sandboxes."""
    low = setup_script.lower()
    markers = ("apt-get ", "apt install", "pip install", "curl ", "wget ", "git clone http")
    return any(m in low for m in markers)


def load_termgrade_tasks(
    *,
    task_names: Sequence[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
    include_solution_meta: bool = False,
    offline_only: bool = True,
) -> list[TaskSpec]:
    """Load tasks from `harness-hub/termgrade-train-harbor` (shared `termgrade-base:v1` image)."""
    all_files = _list_repo_files_cached(TERMGRADE_REPO)
    if task_names is None:
        discovered = sorted(
            {f.split("/")[1] for f in all_files if f.startswith("tasks/") and len(f.split("/")) > 2}
        )
        candidates = discovered[offset:]
    else:
        candidates = list(task_names)

    tasks: list[TaskSpec] = []
    for name in candidates:
        if limit is not None and len(tasks) >= limit:
            break
        setup_path = hf_hub_download(
            TERMGRADE_REPO, filename=f"tasks/{name}/environment/setup.sh", repo_type="dataset"
        )
        setup_script = Path(setup_path).read_text(encoding="utf-8")
        if offline_only and _setup_requires_network(setup_script):
            continue
        instr_path = hf_hub_download(
            TERMGRADE_REPO, filename=f"tasks/{name}/instruction.md", repo_type="dataset"
        )
        instruction = Path(instr_path).read_text(encoding="utf-8")
        tests_files = _download_task_subdir_files(
            TERMGRADE_REPO, f"tasks/{name}/tests/", all_files
        )
        meta: dict[str, Any] = {"repo": TERMGRADE_REPO, "task_name": name}
        if include_solution_meta:
            meta["solution_files"] = _download_task_subdir_files(
                TERMGRADE_REPO, f"tasks/{name}/solution/", all_files
            )
        tasks.append(
            TaskSpec(
                task_id=f"termgrade::{name}",
                prompt=instruction,
                verifier=_make_harbor_verifier(tests_files=tests_files, timeout_s=180.0),
                pool_name="termgrade",
                docker_image=TERMGRADE_IMAGE,
                setup_command=setup_script,
                workdir="/",
                metadata=meta,
            )
        )
    return tasks


def load_scale800_tasks(
    *,
    heldout: bool = False,
    python_only: bool = True,
    task_names: Sequence[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
    include_solution_meta: bool = False,
) -> list[TaskSpec]:
    """Load tasks from `scale800-harbor` (train) or `scale800-heldout-harbor` (5 unseen repos)."""
    repo_id = SCALE800_HELDOUT_REPO if heldout else SCALE800_TRAIN_REPO
    all_files = _list_repo_files_cached(repo_id)

    if task_names is None:
        discovered = sorted(
            {f.split("/")[1] for f in all_files if f.startswith("tasks/") and len(f.split("/")) > 2}
        )
        if python_only:
            go_prefixes = ("Masterminds__", "bits-and-blooms__", "gookit__", "gin-gonic__", "go-", "gorilla__", "hashicorp__", "spf13__", "stretchr__", "urfave__")
            discovered = [t for t in discovered if not t.startswith(go_prefixes)]
        selected = discovered[offset : (offset + limit) if limit is not None else None]
    else:
        selected = list(task_names)

    tasks: list[TaskSpec] = []
    for name in selected:
        instr_path = hf_hub_download(
            repo_id, filename=f"tasks/{name}/instruction.md", repo_type="dataset"
        )
        toml_path = hf_hub_download(
            repo_id, filename=f"tasks/{name}/task.toml", repo_type="dataset"
        )
        instruction = Path(instr_path).read_text(encoding="utf-8")
        toml_text = Path(toml_path).read_text(encoding="utf-8")
        docker_image = f"ghcr.io/younesbelkada/scale800:{name}"
        for line in toml_text.splitlines():
            if line.strip().startswith("docker_image"):
                docker_image = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

        tests_files = _download_task_subdir_files(repo_id, f"tasks/{name}/tests/", all_files)
        meta: dict[str, Any] = {"repo": repo_id, "task_name": name, "heldout": heldout}
        if include_solution_meta:
            meta["solution_files"] = _download_task_subdir_files(
                repo_id, f"tasks/{name}/solution/", all_files
            )
        tasks.append(
            TaskSpec(
                task_id=f"scale800::{name}",
                prompt=(
                    f"{instruction}\n\n"
                    "The repository is checked out in `/testbed/repo` (your current working directory). "
                    "Fix the issue cleanly and verify with the repo's test suite."
                ),
                verifier=_make_harbor_verifier(tests_files=tests_files, timeout_s=300.0),
                pool_name="scale800",
                docker_image=docker_image,
                workdir="/testbed/repo",
                metadata=meta,
            )
        )
    return tasks


def load_cyber_tasks(
    *,
    task_names: Sequence[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
    include_solution_meta: bool = False,
) -> list[TaskSpec]:
    """Load Cedar & OpenFGA authorization tasks from `UltraTerminal/bundles/cyber-authorization.tar.gz`."""
    tar_path = hf_hub_download(
        ULTRATERMINAL_REPO, filename=CYBER_BUNDLE_PATH, repo_type="dataset"
    )
    tasks: list[TaskSpec] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        discovered = sorted(
            {n.split("/")[1] for n in names if n.startswith("tasks/") and len(n.split("/")) > 2}
        )
        if task_names is None:
            selected = discovered[offset : (offset + limit) if limit is not None else None]
        else:
            selected = list(task_names)

        by_task: dict[str, list[str]] = {t: [] for t in selected}
        selected_set = set(selected)
        for n in names:
            parts = n.split("/")
            if len(parts) >= 3 and parts[0] == "tasks" and parts[1] in selected_set:
                by_task[parts[1]].append(n)

        for name in selected:
            t_entries = by_task[name]
            instr_entry = f"tasks/{name}/instruction.md"
            member = tf.extractfile(instr_entry)
            if member is None:
                continue
            instruction = member.read().decode("utf-8")

            tests_prefix = f"tasks/{name}/tests/"
            tests_files: dict[str, bytes] = {}
            sol_prefix = f"tasks/{name}/solution/"
            sol_files: dict[str, bytes] = {}

            for entry in t_entries:
                if entry.startswith(tests_prefix) and not entry.endswith("/"):
                    fobj = tf.extractfile(entry)
                    if fobj is not None:
                        tests_files[entry[len(tests_prefix) :]] = fobj.read()
                elif include_solution_meta and entry.startswith(sol_prefix) and not entry.endswith("/"):
                    fobj = tf.extractfile(entry)
                    if fobj is not None:
                        sol_files[entry[len(sol_prefix) :]] = fobj.read()

            meta: dict[str, Any] = {"repo": ULTRATERMINAL_REPO, "task_name": name}
            if include_solution_meta:
                meta["solution_files"] = sol_files

            tasks.append(
                TaskSpec(
                    task_id=f"cyber::{name}",
                    prompt=instruction,
                    verifier=_make_harbor_verifier(tests_files=tests_files, timeout_s=120.0),
                    pool_name="cyber",
                    docker_image=CYBER_IMAGE,
                    workdir="/workspace",
                    metadata=meta,
                )
            )
    return tasks


def build_dev_panel(
    *,
    n_termgrade: int = 8,
    n_scale800: int = 8,
    n_cyber: int = 4,
    n_rlm_per_subtype: int = 3,
) -> list[TaskSpec]:
    """Build the 32-task held-out Dev panel (8 TermGrade + 8 Scale800 unseen + 4 Cyber + 12 RLM/Scope).

    Strict train/dev isolation:
    - TermGrade Dev: last `n_termgrade` tasks (`offset=880`), excluded from train (`offset=0..879`)
    - Scale800 Dev: `scale800-heldout-harbor` (5 completely unseen repos: `h11`, `click`, `pydantic`)
    - Cyber Dev: last `n_cyber` tasks (`offset=950`), excluded from train (`offset=0..949`)
    - RLM/Scope Dev: dedicated held-out seeds `90_000+`
    """
    dev: list[TaskSpec] = []
    if n_termgrade > 0:
        dev.extend(load_termgrade_tasks(offset=880, limit=n_termgrade))
    if n_scale800 > 0:
        # Spread across held-out Python repos (click, h11, pydantic)
        all_held_py = load_scale800_tasks(heldout=True, python_only=True, limit=None)
        rng = random.Random(2026)
        chosen = rng.sample(all_held_py, min(n_scale800, len(all_held_py)))
        dev.extend(chosen)
    if n_cyber > 0:
        dev.extend(load_cyber_tasks(offset=950, limit=n_cyber))
    if n_rlm_per_subtype > 0:
        dev.extend(build_rlm_scope_dev_tasks(count_per_subtype=n_rlm_per_subtype))
    return dev


def build_train_mix(
    *,
    n_termgrade: int = 180,
    n_scale800: int = 80,
    n_cyber: int = 40,
    n_rlm_per_subtype: int = 25,
    seed: int = 42,
) -> list[TaskSpec]:
    """Build interleaved multi-pool training set (~45% TermGrade, ~20% Scale800, ~10% Cyber, ~25% RLM/Scope)."""
    pool: list[TaskSpec] = []
    if n_termgrade > 0:
        pool.extend(load_termgrade_tasks(offset=0, limit=n_termgrade))
    if n_scale800 > 0:
        pool.extend(load_scale800_tasks(heldout=False, python_only=True, offset=0, limit=n_scale800))
    if n_cyber > 0:
        pool.extend(load_cyber_tasks(offset=0, limit=n_cyber))
    if n_rlm_per_subtype > 0:
        pool.extend(build_rlm_scope_train_tasks(count_per_subtype=n_rlm_per_subtype))
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool
