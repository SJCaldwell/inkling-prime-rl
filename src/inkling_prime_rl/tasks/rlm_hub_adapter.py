"""Adapter bridging the standalone `/Users/shane/dev/rlm-tasks` package into `TaskSpec`s."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from inkling_prime_rl.rollout import TaskSpec, VerificationResult
from inkling_prime_rl.sandbox_pool import SandboxSession

DEFAULT_RLM_TASKS_SRC = Path("/Users/shane/dev/rlm-tasks/src")


def _import_rlm_tasks(repo_src: Path | None = None) -> Any:
    src = repo_src or DEFAULT_RLM_TASKS_SRC
    src_str = str(src)
    if src.exists() and src_str not in sys.path:
        sys.path.insert(0, src_str)
    import rlm_tasks  # type: ignore[import-not-found]

    return rlm_tasks


def rlm_task_to_task_spec(rlm_task: Any, *, use_f1_reward: bool = False) -> TaskSpec:
    """Wrap one `rlm_tasks.RLMTask` into an `inkling_prime_rl.rollout.TaskSpec`."""

    async def verifier(
        session: SandboxSession,
        final_answer: str,
        scope_events,
    ) -> VerificationResult:
        del scope_events
        try:
            output_text: str | None = await session.read_workspace_file(
                rlm_task.expected_output_path
            )
        except Exception:
            output_text = None

        grade = rlm_task.grade(output_text, final_answer)
        reward = float(grade.f1) if use_f1_reward else float(grade.reward)
        detail = (
            f"family={rlm_task.family} exact={int(grade.passed)} "
            f"f1={grade.f1:.3f} P={grade.precision:.3f} R={grade.recall:.3f} | {grade.detail[:200]}"
        )
        return VerificationResult(
            reward=reward,
            passed=bool(grade.passed),
            detail=detail,
        )

    return TaskSpec(
        task_id=f"rlm::{rlm_task.task_id}",
        prompt=rlm_task.prompt,
        workspace_files=rlm_task.workspace_files,
        verifier=verifier,
        pool_name=f"rlm_{rlm_task.family}",
        metadata={
            "family": rlm_task.family,
            "split": rlm_task.split,
            "expected_output_path": rlm_task.expected_output_path,
            "total_workspace_chars": rlm_task.total_workspace_chars,
            **dict(rlm_task.metadata),
        },
    )


def load_rlm_hub_dev_tasks(
    *,
    count_per_family: int = 3,
    base_seed: int = 90_000,
    use_f1_reward: bool = False,
    families: tuple[str, ...] | None = None,
    repo_src: Path | None = None,
) -> list[TaskSpec]:
    mod = _import_rlm_tasks(repo_src)
    raw = mod.build_dev_tasks(count_per_family=count_per_family, base_seed=base_seed)
    if families is not None:
        raw = [t for t in raw if t.family in families]
    return [rlm_task_to_task_spec(t, use_f1_reward=use_f1_reward) for t in raw]


def load_rlm_hub_train_tasks(
    *,
    count_per_family: int = 25,
    base_seed: int = 1_000,
    use_f1_reward: bool = False,
    families: tuple[str, ...] | None = None,
    repo_src: Path | None = None,
) -> list[TaskSpec]:
    mod = _import_rlm_tasks(repo_src)
    raw = mod.build_train_tasks(count_per_family=count_per_family, base_seed=base_seed)
    if families is not None:
        raw = [t for t in raw if t.family in families]
    return [rlm_task_to_task_spec(t, use_f1_reward=use_f1_reward) for t in raw]
