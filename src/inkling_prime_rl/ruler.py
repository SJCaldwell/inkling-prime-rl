"""Agentic RLM-Judging-RLM RULER (Group-Relative LLM-Elicited Rewards).

Combines OpenPipe's RULER (group-relative scoring over deduplicated G-rollout trajectories)
with an **agentic `prime-agent` RLM judge** (`thinkingmachines/Inkling-2-Small` running inside
a sandboxed `python_repl`) that programmatically inspects `manifest.json` plus every Root turn
and every Depth-1 child subagent transcript in `rollouts/r0.json ... rollouts/r{G-1}.json`.

Crucial anti-reward-hacking guarantee (`combine_verifiable_and_ruler`):
- Ground-truth verifiable outcomes (`passed`, `raw_reward`) remain the hard outer tier:
  - Passing rollouts map to `[0.70, 1.00]` (`0.70 + 0.30 * ruler_score`)
  - Failing rollouts map to `[0.00, 0.65]` (`0.45 * raw_reward + 0.20 * ruler_score`)
  - Scope violations always map to `0.0`.
- A failing rollout can NEVER outscore a passing rollout (`0.65 < 0.70`), while RULER breaks
  both `[1, 1, 1, 1]` all-pass ties and `[0, 0, 0, 0]` all-fail ties with crisp comparative
  signal on shard sizing, parallel orchestration, event-driven waiting, and subagent efficiency.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any

from inkling_prime_rl.rollout import (
    EpisodeResult,
    PolicyBackend,
    RolloutConfig,
    TaskSpec,
    VerificationResult,
    run_episode,
)
from inkling_prime_rl.sandbox_pool import LocalSandboxPool, SandboxPool, SandboxSession
from inkling_prime_rl.tito import TITOTrajectoryBuilder


@dataclass(frozen=True)
class RulerConfig:
    """Configuration for the Agentic RLM-Judging-RLM RULER scorer."""

    judge_model: str = "thinkingmachines/Inkling-2-Small"
    judge_max_turns: int = 20
    judge_max_tokens_per_turn: int = 8192
    judge_temperature: float = 0.2
    judge_concurrency: int = 8
    judge_timeout_s: float = 240.0
    allow_judge_subagents: bool = True
    judge_subagent_max_turns: int = 4
    enable_no_tool_retry: bool = True
    # Strict fail < pass hybrid weighting: max_fail (0.65) < min_pass (0.70)
    pass_base_reward: float = 0.70
    pass_ruler_weight: float = 0.30
    fail_raw_weight: float = 0.45
    fail_ruler_weight: float = 0.20
    enable_turn_scores: bool = False
    save_judgments_path: Path | None = None

    def __post_init__(self) -> None:
        max_fail = self.fail_raw_weight + self.fail_ruler_weight
        if max_fail >= self.pass_base_reward:
            raise ValueError(
                f"Hybrid RULER weights must preserve fail < pass strictly: "
                f"max_fail={max_fail:.3f} >= pass_base={self.pass_base_reward:.3f}"
            )


@dataclass(frozen=True)
class RulerGroupVerdict:
    """Result of judging one G-rollout group."""

    task_id: str
    pool_name: str
    ok: bool
    scores: tuple[float, ...]
    rationale: str
    judge_turns: int
    judge_sub_calls: int
    judge_tokens: int
    judge_wall_seconds: float
    turn_scores: tuple[dict[int, float], ...] = ()
    retry_used: bool = False
    error: str | None = None


def combine_verifiable_and_ruler(
    *,
    passed: bool,
    raw_reward: float,
    ruler_score: float,
    has_scope_violation: bool = False,
    cfg: RulerConfig | None = None,
) -> float:
    """Combine verifiable outcome and group-relative RULER score with strict `fail < pass`."""
    c = cfg or RulerConfig()
    if has_scope_violation:
        return 0.0
    raw = max(0.0, min(1.0, float(raw_reward)))
    rs = max(0.0, min(1.0, float(ruler_score)))
    if passed:
        return c.pass_base_reward + c.pass_ruler_weight * rs
    return c.fail_raw_weight * raw + c.fail_ruler_weight * rs


def build_ruler_workspace_files(group: Sequence[EpisodeResult]) -> dict[str, str]:
    """Serialize a G-rollout group into deduplicated `manifest.json` + `rollouts/r{i}.json`."""
    if not group:
        raise ValueError("Cannot build RULER workspace for empty rollout group")

    first = group[0]
    summary_rows: list[dict[str, Any]] = []
    files: dict[str, str] = {}

    for idx, ep in enumerate(group):
        m = ep.metrics
        trace = ep.trace or {}
        subagents = trace.get("subagents") or []
        root_turns = trace.get("root_turns") or []
        summary_rows.append(
            {
                "idx": idx,
                "passed": bool(ep.passed),
                "raw_reward": round(float(ep.raw_reward), 4),
                "verifier_detail": str(ep.verifier_detail)[:300],
                "turns": int(m.turns),
                "max_turns_hit": bool(m.max_turns_hit),
                "duration_seconds": round(float(m.duration_seconds), 2),
                "tool_calls": int(m.tool_calls),
                "tool_errors": int(m.tool_errors),
                "unknown_tool_calls": int(m.unknown_tool_calls),
                "sub_calls": int(m.sub_calls),
                "subagents_completed": int(m.subagents_completed),
                "subagents_failed": int(m.subagents_failed),
                "parallel_batch_widths": list(m.parallel_batch_widths),
                "rlm_spawn_many_calls": int(m.rlm_spawn_many_calls),
                "rlm_spawn_calls": int(m.rlm_spawn_calls),
                "rlm_end_turn_calls": int(m.rlm_end_turn_calls),
                "rlm_inbox_read_calls": int(m.rlm_inbox_read_calls),
                "sleep_poll_calls": int(m.sleep_poll_calls),
                "tmp_path_leaks": int(m.tmp_path_leaks),
                "rlm_attr_errors": int(m.rlm_attr_errors),
                "root_assistant_tokens": int(m.total_root_assistant_tokens),
                "subagent_tokens": int(m.total_subagent_sample_tokens),
                "num_root_turns_logged": len(root_turns),
                "num_subagents_logged": len(subagents),
                "final_answer_preview": str(ep.final_answer)[:400],
                "file": f"rollouts/r{idx}.json",
            }
        )

        rollout_doc = {
            "idx": idx,
            "task_id": ep.task_id,
            "pool_name": ep.pool_name,
            "passed": bool(ep.passed),
            "raw_reward": round(float(ep.raw_reward), 4),
            "verifier_detail": str(ep.verifier_detail)[:600],
            "final_answer": str(ep.final_answer)[:2000],
            "metrics": summary_rows[-1],
            "root_turns": root_turns,
            "subagents": subagents,
        }
        files[f"rollouts/r{idx}.json"] = json.dumps(rollout_doc, indent=2)

    manifest = {
        "task_id": first.task_id,
        "pool_name": first.pool_name,
        "agent_role": (first.trace or {}).get("agent_role", first.metrics.agent_role),
        "disallow_subagents": bool((first.trace or {}).get("disallow_subagents", False)),
        "num_rollouts": len(group),
        "task_prompt": first.task_prompt[:2500],
        "rollouts_summary": summary_rows,
    }
    files["manifest.json"] = json.dumps(manifest, indent=2)
    return files


def build_ruler_judge_prompt(num_rollouts: int, *, enable_turn_scores: bool = False) -> str:
    """Build the general, zero-leakage Agentic RLM Judge prompt (episode or turn-level)."""
    if enable_turn_scores:
        output_spec = (
            "4. **Per-Turn Credit Assignment (`turn_scores`):** For each rollout `i`, inspect the "
            "Root turns in `rollouts/r{i}.json['root_turns']` (each has an integer `turn_idx`). "
            "Tag ONLY the pivotal turns that clearly helped or hurt execution with a float in `[-1.0, +1.0]` "
            "(neutral turns may be omitted and default to `0.0`):\n"
            "   - **Positive (`+0.5` to `+1.0`):** decisive problem inspection, clean balanced parallel "
            "fan-out (`spawn_many` / parallel `spawn` with concise child specs), clean aggregation & "
            "verification, or crisp direct Python solve with zero waste.\n"
            "   - **Negative (`-0.5` to `-1.0`):** `asyncio.sleep()` / `time.sleep()` busy-polling, "
            "premature trailing `await rlm.end_turn()` OR premature plain-text waiting messages "
            "(e.g. 'Awaiting last worker.') emitted when all children have already settled without "
            "checking `await rlm.list_subagents()` / disk outputs and writing the final answer (`-1.0`!), "
            "redundant waiting / inbox-checking turns that make zero forward progress, tool/syntax/attribute "
            "errors, `/tmp` leaks, duplicate child names, or theatrical over-spawning on trivial tasks.\n"
            "   - Use the EXACT `turn_idx` integer (as a JSON string key) from `rollouts/r{i}.json`!\n\n"
            "Output requirement:\n"
            f"Write `ruler_scores.json` in your current working directory with exact schema:\n"
            "{\n"
            f'  "scores": [<float in [0,1] for r0>, ..., <float in [0,1] for r{num_rollouts - 1}>],\n'
            f'  "turn_scores": [{{"<turn_idx>": <float in [-1,1]>}}, ... ({num_rollouts} dicts, one per rollout)],\n'
            '  "rationale": "<concise comparison highlighting key pivotal turns>"\n'
            "}\n"
            "Keep your Python inspection compact (combine reads into 1-3 scripts so you write "
            "`ruler_scores.json` well before your turn limit) and confirm in your final message "
            "that `ruler_scores.json` was written."
        )
    else:
        output_spec = (
            "Output requirement:\n"
            f"Write `ruler_scores.json` in your current working directory with exact schema:\n"
            f'{{"scores": [<float for r0>, ..., <float for r{num_rollouts - 1}>], "rationale": "<concise comparison>"}}\n'
            "Every score MUST be a float in `[0.0, 1.0]`. Finish quickly (2-4 Python turns) and confirm "
            "in your final message that `ruler_scores.json` was written."
        )

    return (
        f"You are an expert Agentic RL Trajectory Judge (RULER). Your job is to inspect and "
        f"comparatively score a group of {num_rollouts} rollouts (indices 0..{num_rollouts - 1}) "
        f"that all attempted the SAME task inside `prime-agent` (a Python REPL harness with "
        f"optional recursive subagent spawning).\n\n"
        "Workspace files in your current working directory:\n"
        "- `manifest.json`: deduplicated task prompt, task pool / role metadata, verifier outcomes "
        "(`passed`, `raw_reward`, `verifier_detail`), and side-by-side telemetry for all rollouts.\n"
        "- `rollouts/r0.json` .. `rollouts/r" + str(num_rollouts - 1) + ".json`: full structured "
        "Root turns (`root_turns`, each with integer `turn_idx`) AND every child subagent trace "
        "(`subagents`, including child prompts, child turns, tool uses, errors, and answers).\n\n"
        "How to judge (use `python_repl` programmatically — do NOT guess without inspecting!):\n"
        "1. Load `manifest.json` first. Inspect verifier outcomes and telemetry side by side.\n"
        "2. Programmatically inspect `rollouts/r*.json` (and child `subagents` traces whenever "
        "subagents were spawned) to understand *how* each rollout actually solved or failed the task, "
        "especially when two rollouts tie on `passed`/`raw_reward`.\n"
        "3. Score every rollout `i` relative to the others on `[0.0, 1.0]` using this rubric:\n"
        "   - **Outcome & Verification Rigor (Primary):** Correct, verified answers outrank partial "
        "or failed attempts. Higher partial F1/progress outranks stalled or broken runs.\n"
        "   - **Ideal Long-Context RLM Orchestration (when semantic fan-out is appropriate):**\n"
        "     * Clean programmatic parsing and balanced shard sizing so every Depth-1 worker finishes "
        "quickly (1-3 turns) rather than creating overly huge shards that risk timing out.\n"
        "     * Parallel fan-out (`rlm.spawn_many(...)` or parallel `rlm.spawn(...)` in one cell) "
        "with unique child names and cwd-relative artifact paths (avoiding `/tmp` leaks).\n"
        "     * Event-driven waiting with ZERO `asyncio.sleep()` / `time.sleep()` busy-polling, "
        "and NO premature trailing `await rlm.end_turn()` after children have already settled "
        "(which drops the final answer).\n"
        "     * Concise, unambiguous child prompts and healthy Depth-1 subagent execution (inspect "
        "`subagents[]` for child errors, wasted turns, or incomplete shard coverage).\n"
        "   - **Routing Discipline & Coding Cleanliness:**\n"
        "     * If `disallow_subagents=true` or the task is a direct symbolic/coding task (`termgrade`, "
        "`scale800`, `rlm_routing_inline`), reward fast direct Python solutions with ZERO unnecessary "
        "subagent spawning and ZERO tool errors; penalize theatrical over-spawning or thrashing.\n"
        "     * If `agent_role == 'depth1_worker'`, reward crisp 1-3 turn execution, complete item/ID "
        "coverage, clean JSON/schema adherence, and concise parent reporting.\n"
        "   - **Meaningful Relative Separation:** Spread scores across `[0.0, 1.0]` whenever rollouts "
        "meaningfully differ in orchestration quality, efficiency, or partial progress—especially "
        "breaking all-pass (`[1,1,1,1]`) and all-fail (`[0,0,0,0]`) ties! Only assign equal scores "
        "when two rollouts are genuinely indistinguishable.\n\n"
        + output_spec
    )


def _extract_balanced_json_objects(text: str) -> list[str]:
    """Extract top-level `{...}` JSON substrings using brace depth tracking."""
    out: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for idx, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start : idx + 1])
                    start = -1
    return out


def _parse_scores_payload(
    raw_text: str, expected_len: int
) -> tuple[list[float], list[dict[int, float]], str] | None:
    """Parse and validate `{"scores": [...], "turn_scores": [...], "rationale": "..."}`."""
    candidates: list[str] = [raw_text.strip(), *_extract_balanced_json_objects(raw_text)]
    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        scores_raw = obj.get("scores")
        if not isinstance(scores_raw, list) or len(scores_raw) != expected_len:
            continue
        parsed: list[float] = []
        valid = True
        for val in scores_raw:
            try:
                f = float(val)
            except Exception:
                valid = False
                break
            if not math.isfinite(f):
                valid = False
                break
            parsed.append(max(0.0, min(1.0, f)))
        if not valid:
            continue

        parsed_turns: list[dict[int, float]] = [{} for _ in range(expected_len)]
        raw_ts = obj.get("turn_scores")
        if isinstance(raw_ts, list) and len(raw_ts) == expected_len:
            for i, entry in enumerate(raw_ts):
                if not isinstance(entry, dict):
                    continue
                tmap: dict[int, float] = {}
                for k, v in entry.items():
                    try:
                        tidx = int(k)
                        fv = float(v)
                    except Exception:
                        continue
                    if math.isfinite(fv):
                        tmap[tidx] = max(-1.0, min(1.0, fv))
                parsed_turns[i] = tmap
        return parsed, parsed_turns, str(obj.get("rationale") or "")[:1000]
    return None


class AgenticRulerScorer:
    """Async group-relative RLM judge scoring `RolloutBatch` groups in parallel."""

    def __init__(
        self,
        *,
        judge_policy: PolicyBackend,
        config: RulerConfig | None = None,
        sandbox_pool: SandboxPool | None = None,
    ) -> None:
        self.judge_policy = judge_policy
        self.config = config or RulerConfig()
        self._owns_pool = sandbox_pool is None
        self.sandbox_pool: SandboxPool = sandbox_pool or LocalSandboxPool(
            pool_size=max(2, self.config.judge_concurrency)
        )
        self._started = False
        self._sem = asyncio.Semaphore(max(1, self.config.judge_concurrency))

    async def start(self) -> None:
        if not self._started:
            await self.sandbox_pool.start()
            self._started = True

    async def close(self) -> None:
        if self._owns_pool and self._started:
            await self.sandbox_pool.close()
            self._started = False

    async def judge_group(
        self,
        group: Sequence[EpisodeResult],
        *,
        step: int = 0,
    ) -> RulerGroupVerdict:
        """Run one agentic RLM judge episode on a G-rollout group."""
        await self.start()
        n = len(group)
        if n == 0:
            return RulerGroupVerdict(
                task_id="",
                pool_name="default",
                ok=False,
                scores=(),
                rationale="",
                judge_turns=0,
                judge_sub_calls=0,
                judge_tokens=0,
                judge_wall_seconds=0.0,
                error="empty_group",
            )

        task_id = group[0].task_id
        pool_name = group[0].pool_name
        ws_files = build_ruler_workspace_files(group)
        captured: dict[str, Any] = {}

        async def judge_verifier(
            session: SandboxSession, final_answer: str, _scope_events: Sequence[dict[str, Any]]
        ) -> VerificationResult:
            file_text = ""
            try:
                file_text = await session.read_workspace_file("ruler_scores.json")
            except Exception:
                file_text = ""
            parsed = _parse_scores_payload(file_text, n) if file_text else None
            if parsed is None:
                parsed = _parse_scores_payload(final_answer, n)
            if parsed is not None:
                captured["scores"], captured["turn_scores"], captured["rationale"] = parsed
                return VerificationResult(reward=1.0, passed=True, detail="ruler_scores_ok")
            captured["error"] = f"invalid_or_missing_ruler_scores (file_len={len(file_text)})"
            return VerificationResult(reward=0.0, passed=False, detail=captured["error"])

        judge_task = TaskSpec(
            task_id=f"ruler_s{step}_{task_id[:32]}",
            prompt=build_ruler_judge_prompt(n, enable_turn_scores=self.config.enable_turn_scores),
            verifier=judge_verifier,
            workspace_files=ws_files,
            pool_name="ruler_judge",
            agent_role="root" if self.config.allow_judge_subagents else "depth1_worker",
            max_turns_override=self.config.judge_max_turns,
        )
        judge_rollout_cfg = RolloutConfig(
            max_turns=self.config.judge_max_turns,
            max_tokens_per_turn=self.config.judge_max_tokens_per_turn,
            temperature=self.config.judge_temperature,
            inline_cap_chars=16_000,
            cell_timeout_s=30.0,
            max_sub_calls_per_episode=6 if self.config.allow_judge_subagents else 0,
            subagent_max_turns=self.config.judge_subagent_max_turns,
            subagent_max_tokens_per_turn=4096,
            subagent_temperature=0.2,
            auto_fold_threshold_tokens=96_000,
            max_folds_per_episode=1,
            apply_reward_shaping=False,
        )

        t0 = time.monotonic()
        async with self._sem:
            try:
                ep = await asyncio.wait_for(
                    run_episode(
                        judge_task,
                        policy=self.judge_policy,
                        sandbox_pool=self.sandbox_pool,
                        config=judge_rollout_cfg,
                    ),
                    timeout=self.config.judge_timeout_s,
                )
            except Exception as exc:
                return RulerGroupVerdict(
                    task_id=task_id,
                    pool_name=pool_name,
                    ok=False,
                    scores=tuple(0.5 for _ in range(n)),
                    rationale="",
                    judge_turns=0,
                    judge_sub_calls=0,
                    judge_tokens=0,
                    judge_wall_seconds=time.monotonic() - t0,
                    error=f"{type(exc).__name__}: {exc}",
                )

        judge_tokens = (
            ep.metrics.uncached_prefill_tokens
            + ep.metrics.cached_prefill_tokens
            + ep.metrics.total_root_assistant_tokens
            + ep.metrics.total_subagent_sample_tokens
        )
        if "scores" in captured:
            return RulerGroupVerdict(
                task_id=task_id,
                pool_name=pool_name,
                ok=True,
                scores=tuple(captured["scores"]),
                turn_scores=tuple(captured.get("turn_scores") or [{} for _ in range(n)]),
                rationale=str(captured.get("rationale") or ""),
                judge_turns=int(ep.metrics.turns),
                judge_sub_calls=int(ep.metrics.sub_calls),
                judge_tokens=int(judge_tokens),
                judge_wall_seconds=time.monotonic() - t0,
                retry_used=False,
            )

        # Tool-free forced JSON finalization retry ("NO MORE TOOLS — OUTPUT THE JSON NOW")
        if self.config.enable_no_tool_retry:
            retry_parsed, retry_toks = await self._force_json_finalization(
                ws_files=ws_files,
                group=group,
                judge_ep=ep,
            )
            judge_tokens += retry_toks
            if retry_parsed is not None:
                r_scores, r_turns, r_rationale = retry_parsed
                return RulerGroupVerdict(
                    task_id=task_id,
                    pool_name=pool_name,
                    ok=True,
                    scores=tuple(r_scores),
                    turn_scores=tuple(r_turns),
                    rationale=r_rationale,
                    judge_turns=int(ep.metrics.turns) + 1,
                    judge_sub_calls=int(ep.metrics.sub_calls),
                    judge_tokens=int(judge_tokens),
                    judge_wall_seconds=time.monotonic() - t0,
                    retry_used=True,
                )

        return RulerGroupVerdict(
            task_id=task_id,
            pool_name=pool_name,
            ok=False,
            scores=tuple(0.5 for _ in range(n)),
            rationale="",
            judge_turns=int(ep.metrics.turns),
            judge_sub_calls=int(ep.metrics.sub_calls),
            judge_tokens=int(judge_tokens),
            judge_wall_seconds=time.monotonic() - t0,
            retry_used=self.config.enable_no_tool_retry,
            error=str(captured.get("error") or "judge_no_verdict"),
        )

    async def _force_json_finalization(
        self,
        *,
        ws_files: dict[str, str],
        group: Sequence[EpisodeResult],
        judge_ep: EpisodeResult,
    ) -> tuple[tuple[list[float], list[dict[int, float]], str] | None, int]:
        """Force a single tool-free JSON completion when the judge exhausts turns or skips output."""
        n = len(group)
        notes: list[str] = []
        for tr in (judge_ep.trace or {}).get("root_turns") or []:
            tidx = tr.get("turn_idx")
            if tr.get("reasoning_preview"):
                notes.append(f"[Judge turn {tidx} note] {str(tr['reasoning_preview'])[:500]}")
            for tc in tr.get("tool_calls") or []:
                out_prev = str(tc.get("output_preview") or "").strip()
                if out_prev:
                    notes.append(f"[Judge turn {tidx} stdout]\n{out_prev[:1200]}")
        digest = "\n\n".join(notes)
        if len(digest) > 14_000:
            digest = digest[-14_000:]

        valid_turn_idxs = [
            [int(tr.get("turn_idx", k)) for k, tr in enumerate((ep.trace or {}).get("root_turns") or [])]
            for ep in group
        ]
        schema_block = (
            '{\n'
            f'  "scores": [<float in [0,1] for r0>, ..., <float in [0,1] for r{n - 1}>],\n'
            f'  "turn_scores": [{{"<turn_idx>": <float in [-1,1]>}}, ... ({n} dicts)],\n'
            '  "rationale": "<concise comparative rationale>"\n'
            '}'
            if self.config.enable_turn_scores
            else (
                f'{{"scores": [<float in [0,1] for r0>, ..., <float in [0,1] for r{n - 1}>], '
                '"rationale": "<concise comparative rationale>"}'
            )
        )
        turn_hint = (
            f"\nValid integer `turn_idx` keys per rollout: {json.dumps(valid_turn_idxs)}\n"
            if self.config.enable_turn_scores
            else ""
        )

        user_msg = (
            "STOP — YOUR TOOL BUDGET HAS ENDED AND NO MORE TOOLS ARE AVAILABLE.\n"
            "Based on `manifest.json` and your inspection outputs below, immediately output ONLY "
            "the final JSON verdict object (no markdown fences, no prose outside the JSON).\n\n"
            f"### manifest.json\n{ws_files.get('manifest.json', '')[:12000]}\n\n"
            f"### Your Python Inspection Findings\n{digest or '(no stdout captured)'}\n"
            f"{turn_hint}\n"
            f"### Required JSON Schema\n{schema_block}\n"
            "Output ONLY the valid JSON object now:"
        )
        builder = TITOTrajectoryBuilder()
        builder.start(
            system_prompt=(
                "You are finalizing an Agentic RL Trajectory Judge (RULER) evaluation. "
                "NO tools are available. Output ONLY a single valid JSON object matching the schema."
            ),
            user_prompt=user_msg,
            tools=None,
        )
        try:
            prompt_toks = builder.current_prompt_tokens
            sample = await asyncio.wait_for(
                self.judge_policy.sample(
                    prompt_toks,
                    max_tokens=2048,
                    temperature=0.1,
                    stop_tokens=builder.stop_tokens,
                ),
                timeout=60.0,
            )
            parsed_turn = builder.append_assistant_turn(sample.tokens, sample.logprobs)
            toks_used = len(prompt_toks) + len(sample.tokens)
            parsed = _parse_scores_payload(parsed_turn.content_text or "", n)
            if parsed is None and parsed_turn.reasoning_text:
                parsed = _parse_scores_payload(parsed_turn.reasoning_text, n)
            return parsed, toks_used
        except Exception:
            return None, 0

    async def score_batch(
        self,
        grouped_episodes: Sequence[Sequence[EpisodeResult]],
        *,
        step: int = 0,
    ) -> dict[str, float]:
        """Judge all G-rollout groups in parallel and update `ep.reward` in-place."""
        t0 = time.monotonic()
        verdicts = list(
            await asyncio.gather(
                *(self.judge_group(grp, step=step) for grp in grouped_episodes)
            )
        )

        ok_count = 0
        all_pass_groups = 0
        all_pass_broken = 0
        all_fail_groups = 0
        all_fail_broken = 0
        score_stds: list[float] = []
        all_scores: list[float] = []
        raw_rewards: list[float] = []
        hybrid_rewards: list[float] = []
        judge_turns: list[int] = []
        judge_sub_calls = 0
        judge_tokens_total = 0
        groups_with_turn_scores = 0
        total_tagged_turns = 0
        total_eps = 0
        retry_recovered_count = 0

        log_records: list[dict[str, Any]] = []

        for grp, v in zip(grouped_episodes, verdicts, strict=True):
            if not grp:
                continue
            total_eps += len(grp)
            judge_turns.append(v.judge_turns)
            judge_sub_calls += v.judge_sub_calls
            judge_tokens_total += v.judge_tokens

            is_all_pass = all(ep.passed for ep in grp)
            is_all_fail = all((not ep.passed) and ep.raw_reward <= 1e-9 for ep in grp)
            if is_all_pass:
                all_pass_groups += 1
            if is_all_fail:
                all_fail_groups += 1

            if v.ok and len(v.scores) == len(grp):
                ok_count += 1
                if v.retry_used:
                    retry_recovered_count += 1
                all_scores.extend(v.scores)
                if len(v.scores) > 1:
                    sd = statistics.pstdev(v.scores)
                    score_stds.append(sd)
                    if sd > 1e-4:
                        if is_all_pass:
                            all_pass_broken += 1
                        if is_all_fail:
                            all_fail_broken += 1
                t_scores_seq = (
                    v.turn_scores
                    if len(v.turn_scores) == len(grp)
                    else tuple({} for _ in range(len(grp)))
                )
                grp_tagged = sum(len(ts) for ts in t_scores_seq)
                if grp_tagged > 0:
                    groups_with_turn_scores += 1
                    total_tagged_turns += grp_tagged
                for ep, rs, ts in zip(grp, v.scores, t_scores_seq, strict=True):
                    raw_rewards.append(ep.raw_reward)
                    ep.reward = combine_verifiable_and_ruler(
                        passed=ep.passed,
                        raw_reward=ep.raw_reward,
                        ruler_score=rs,
                        has_scope_violation=ep.metrics.has_scope_violation,
                        cfg=self.config,
                    )
                    if self.config.enable_turn_scores:
                        ep.turn_scores = dict(ts)
                    hybrid_rewards.append(ep.reward)
            else:
                # Fail-safe fallback: preserve ground-truth raw_reward unchanged
                for ep in grp:
                    raw_rewards.append(ep.raw_reward)
                    ep.reward = 0.0 if ep.metrics.has_scope_violation else float(ep.raw_reward)
                    ep.turn_scores = {}
                    hybrid_rewards.append(ep.reward)

            log_records.append(
                {
                    "step": step,
                    "task_id": v.task_id,
                    "pool_name": v.pool_name,
                    "ok": v.ok,
                    "passed": [ep.passed for ep in grp],
                    "raw_rewards": [round(ep.raw_reward, 4) for ep in grp],
                    "ruler_scores": [round(s, 4) for s in v.scores],
                    "turn_scores": [
                        {str(k): round(val, 3) for k, val in ts.items()}
                        for ts in (v.turn_scores or [])
                    ],
                    "hybrid_rewards": [round(ep.reward, 4) for ep in grp],
                    "rationale": v.rationale,
                    "judge_turns": v.judge_turns,
                    "judge_sub_calls": v.judge_sub_calls,
                    "judge_tokens": v.judge_tokens,
                    "judge_wall_seconds": round(v.judge_wall_seconds, 2),
                    "retry_used": v.retry_used,
                    "error": v.error,
                }
            )

        if self.config.save_judgments_path is not None and log_records:
            self.config.save_judgments_path.parent.mkdir(parents=True, exist_ok=True)
            with self.config.save_judgments_path.open("a", encoding="utf-8") as f:
                for rec in log_records:
                    f.write(json.dumps(rec) + "\n")

        n_groups = max(1, len(grouped_episodes))
        metrics: dict[str, float] = {
            "ruler/judge_parse_ok_rate": ok_count / n_groups,
            "ruler/judge_retry_recovered_rate": retry_recovered_count / n_groups,
            "ruler/judge_turns_p50": float(statistics.median(judge_turns)) if judge_turns else 0.0,
            "ruler/judge_sub_calls_per_group": judge_sub_calls / n_groups,
            "ruler/judge_tokens_step": float(judge_tokens_total),
            "ruler/judge_wall_seconds": time.monotonic() - t0,
            "ruler/score_mean": sum(all_scores) / max(1, len(all_scores)) if all_scores else 0.0,
            "ruler/score_std_mean": sum(score_stds) / max(1, len(score_stds)) if score_stds else 0.0,
            "ruler/all_pass_groups": float(all_pass_groups),
            "ruler/all_pass_broken_rate": (
                all_pass_broken / all_pass_groups if all_pass_groups > 0 else 0.0
            ),
            "ruler/all_fail_groups": float(all_fail_groups),
            "ruler/all_fail_broken_rate": (
                all_fail_broken / all_fail_groups if all_fail_groups > 0 else 0.0
            ),
            "ruler/raw_reward_mean": sum(raw_rewards) / max(1, len(raw_rewards)),
            "ruler/hybrid_reward_mean": sum(hybrid_rewards) / max(1, len(hybrid_rewards)),
        }
        if self.config.enable_turn_scores:
            metrics["ruler/turn_scores_present_rate"] = groups_with_turn_scores / n_groups
            metrics["ruler/tagged_turns_per_ep"] = total_tagged_turns / max(1, total_eps)
        return metrics
