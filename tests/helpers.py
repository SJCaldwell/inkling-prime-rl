"""Shared helpers for multi-turn Prime Agent tests."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tml_renderers import chat
from tml_renderers.renderers import Inkling2

from inkling_prime_rl.prime_surface import get_prime_agent_tools
from inkling_prime_rl.rollout import PolicySample


def load_tinker_api_key() -> str | None:
    """Load TINKER_API_KEY from environment or Month 1 .env without printing it."""
    key = os.environ.get("TINKER_API_KEY")
    if key:
        return key
    for env_path in (
        Path("/Users/shane/dev/inkling-prime-rl/.env"),
        Path("/Users/shane/dev/rlvr-single-turn-lab/.env"),
    ):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("TINKER_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        os.environ["TINKER_API_KEY"] = val
                        return val
    return None


def render_inkling2_assistant_turn(
    *,
    reasoning: str,
    content: str | None = None,
    python_code: str | None = None,
    tool_call_id: str = "call_0",
    tool_name: str = "python_repl",
) -> list[int]:
    """Render an authentic `Inkling2` assistant turn (thinking + optional tool call or text)."""
    r = Inkling2()
    asst_dict: dict[str, Any] = {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": content,
    }
    if python_code is not None:
        asst_dict["tool_calls"] = [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps({"code": python_code}),
                },
            }
        ]
    msgs = chat.MessageList.from_openai_chat_dicts(
        [
            {"role": "system", "content": "stub"},
            {"role": "user", "content": "stub"},
            asst_dict,
        ],
        tools=get_prime_agent_tools(),
    )
    sft = r.render_for_sft(msgs)[0]
    toks = [int(t) for sp in sft.input_token_spans for t in sp.span.tokens]
    weights = list(sft.per_token_loss_weight_unshifted)
    return [tok for tok, w in zip(toks, weights, strict=True) if w > 0.0]


class ScriptedInklingPolicy:
    """Deterministic `PolicyBackend` emitting authentic `Inkling2` turns for Root and Subagents."""

    def __init__(
        self,
        root_turns: Sequence[list[int]],
        subagent_turns: Sequence[list[int]] | None = None,
        *,
        default_logprob: float = -0.35,
    ) -> None:
        self._root_turns = list(root_turns)
        self._sub_turns = list(subagent_turns or [])
        self._root_idx = 0
        self._sub_idx = 0
        self._default_logprob = default_logprob
        self._renderer = Inkling2()
        self.model_name = "scripted-inkling2"

    async def sample(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        temperature: float,
        stop_tokens: Sequence[int],
    ) -> PolicySample:
        del max_tokens, temperature, stop_tokens
        decoded = self._renderer.tokenizer.decode(list(prompt_tokens))
        if "# prime-agent subagent" in decoded or "Recursive agent depth: 1" in decoded:
            if self._sub_idx >= len(self._sub_turns):
                raise AssertionError("ScriptedInklingPolicy ran out of subagent turns")
            toks = list(self._sub_turns[self._sub_idx])
            self._sub_idx += 1
        else:
            if self._root_idx >= len(self._root_turns):
                raise AssertionError("ScriptedInklingPolicy ran out of root turns")
            toks = list(self._root_turns[self._root_idx])
            self._root_idx += 1
        # Give deterministic distinct logprobs so alignment checks can verify every token
        lps = [self._default_logprob - 0.001 * (i % 17) for i in range(len(toks))]
        return PolicySample(tokens=toks, logprobs=lps, stop_reason="stop")
