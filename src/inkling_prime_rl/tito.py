"""Tokens-In-Tokens-Out (TITO) trajectory builder and Datum encoder for `Inkling2`.

Guarantees:
1. Zero silent retokenization drift across turns: sampled assistant tokens are appended
   verbatim and bridged to subsequent tool/user turns via `Inkling2.bridge_to_next_turn`,
   asserting strict prefix invariance at every turn boundary.
2. Exact Root-only masking: `loss_mask == 1.0` strictly on Root assistant tokens
   (reasoning + tool calls + final text), and `loss_mask == 0.0` (hence `advantage == 0.0`)
   on every prompt, REPL stdout, tool-error, sub-agent return, and compaction-summary token.
3. Context-folding continuity: mid-episode compaction seals the pre-fold `TITOSegment`
   (with exact rollout token IDs & sampling logprobs) and opens a fresh post-fold
   `TITOSegment` from the compacted summary, so both segments enter the training batch cleanly.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2

SpanKind = Literal[
    "prompt",
    "assistant",
    "tool_stdout",
    "tool_error",
    "subagent_return",
    "compaction_summary",
]


@dataclass(frozen=True)
class TaggedTokenSpan:
    """Auditable span annotation for every token in a `TITOSegment`."""

    kind: SpanKind
    start: int
    end: int
    turn_index: int
    trainable: bool


@dataclass(frozen=True)
class ParsedToolCall:
    """One parsed tool call emitted by `Inkling2`."""

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None
    parse_error: str | None = None


@dataclass(frozen=True)
class ParsedAssistantTurn:
    """Structured parse of one Root or sub-agent assistant turn."""

    tokens: tuple[int, ...]
    logprobs: tuple[float, ...]
    reasoning_text: str
    content_text: str
    tool_calls: tuple[ParsedToolCall, ...]
    raw_messages: tuple[Any, ...]
    parse_error: str | None = None


@dataclass(frozen=True)
class ToolResponsePayload:
    """One tool result to bridge into the conversation with explicit span kind for auditing."""

    tool_call_id: str
    tool_name: str
    content: str
    span_kind: SpanKind = "tool_stdout"


@dataclass
class TITOSegment:
    """One contiguous, strictly prefix-invariant TITO token stream (pre-fold or post-fold)."""

    segment_index: int
    tokens: list[int] = field(default_factory=list)
    sampling_logprobs: list[float] = field(default_factory=list)
    loss_mask: list[float] = field(default_factory=list)
    tagged_spans: list[TaggedTokenSpan] = field(default_factory=list)
    folded_from_summary: bool = False
    unknown_tool_turn_indices: set[int] = field(default_factory=set)

    @property
    def total_tokens(self) -> int:
        return len(self.tokens)

    @property
    def trainable_token_count(self) -> int:
        return sum(1 for m in self.loss_mask if m > 0.0)

    @property
    def has_trainable_tokens(self) -> bool:
        return self.trainable_token_count > 0

    def append_span(
        self,
        new_tokens: Sequence[int],
        *,
        kind: SpanKind,
        turn_index: int,
        trainable: bool,
        logprobs: Sequence[float] | None = None,
    ) -> None:
        if not new_tokens:
            return
        n = len(new_tokens)
        if trainable:
            if logprobs is None or len(logprobs) != n:
                raise ValueError(
                    f"Trainable span requires logprobs of identical length ({n}), got "
                    f"{None if logprobs is None else len(logprobs)}"
                )
            lp_list = [float(lp) for lp in logprobs]
            mask_val = 1.0
        else:
            lp_list = [0.0] * n
            mask_val = 0.0

        start = len(self.tokens)
        self.tokens.extend(int(t) for t in new_tokens)
        self.sampling_logprobs.extend(lp_list)
        self.loss_mask.extend([mask_val] * n)
        self.tagged_spans.append(
            TaggedTokenSpan(
                kind=kind,
                start=start,
                end=len(self.tokens),
                turn_index=turn_index,
                trainable=trainable,
            )
        )


def _flatten_spans(spans: Sequence[chat.TokenSpan]) -> list[int]:
    out: list[int] = []
    for sp in spans:
        inner = sp.span
        if not isinstance(inner, chat.EncodedTextTokenSpan):
            raise TypeError(f"Expected EncodedTextTokenSpan, got {type(inner).__name__}")
        out.extend(int(t) for t in inner.tokens)
    return out


def parse_assistant_messages(
    parser: Any,
    sampled_tokens: Sequence[int],
    sampled_logprobs: Sequence[float],
) -> ParsedAssistantTurn:
    """Parse raw `Inkling2` assistant tokens into reasoning, final text, and tool calls.

    Handles `tml_renderers.parse_errors.ParseError` (e.g., `unterminated_content` on
    max_tokens truncation or `tool_schema_wrong_type` on malformed tool JSON) gracefully
    without crashing the rollout so exact TITO tokens stay intact for RL training.
    """
    try:
        parsed = parser.parse_tokens(list(sampled_tokens))
    except Exception as exc:
        return ParsedAssistantTurn(
            tokens=tuple(int(t) for t in sampled_tokens),
            logprobs=tuple(float(lp) for lp in sampled_logprobs),
            reasoning_text="",
            content_text="",
            tool_calls=(),
            raw_messages=(),
            parse_error=f"{type(exc).__name__}: {exc}",
        )

    raw_msgs = list(parsed.messages)
    openai_dicts = chat.MessageList(raw_msgs).to_openai_chat_dicts()

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[ParsedToolCall] = []

    for msg_dict in openai_dicts:
        rc = msg_dict.get("reasoning_content")
        if isinstance(rc, str) and rc:
            reasoning_parts.append(rc)
        content = msg_dict.get("content")
        if isinstance(content, str) and content:
            content_parts.append(content)
        for idx, tc in enumerate(msg_dict.get("tool_calls") or []):
            fn = tc.get("function") or {}
            tc_id = str(tc.get("id") or f"call_{idx}")
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args_str = json.dumps(raw_args)
                parsed_args: dict[str, Any] | None = raw_args
                parse_err = None
            else:
                args_str = str(raw_args or "{}")
                try:
                    loaded = json.loads(args_str)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                        parse_err = None
                    else:
                        parsed_args = None
                        parse_err = f"Tool arguments JSON must be an object, got {type(loaded).__name__}"
                except json.JSONDecodeError as exc:
                    parsed_args = None
                    parse_err = f"Invalid JSON arguments: {exc}"
            tool_calls.append(
                ParsedToolCall(
                    id=tc_id,
                    name=name,
                    arguments_raw=args_str,
                    arguments=parsed_args,
                    parse_error=parse_err,
                )
            )

    return ParsedAssistantTurn(
        tokens=tuple(int(t) for t in sampled_tokens),
        logprobs=tuple(float(lp) for lp in sampled_logprobs),
        reasoning_text="\n".join(reasoning_parts),
        content_text="\n".join(content_parts),
        tool_calls=tuple(tool_calls),
        raw_messages=tuple(raw_msgs),
    )


class TITOTrajectoryBuilder:
    """Manages multi-turn TITO token accumulation and mid-episode context folding for `Inkling2`."""

    def __init__(self, *, effort: float | None = None) -> None:
        self.renderer = Inkling2(effort=effort)
        stop = self.renderer.stop()
        if isinstance(stop, list):
            self.stop_tokens: list[int] = [int(t) for t in stop]
        elif isinstance(stop, int):
            self.stop_tokens = [stop]
        else:
            self.stop_tokens = []

        self._system_prompt: str = ""
        self._user_prompt: str = ""
        self._tools: list[dict[str, Any]] = []
        self._sealed_segments: list[TITOSegment] = []
        self._active_segment: TITOSegment | None = None
        self._parser: Any = None
        self._history_messages: list[chat.Message] = []
        self._turn_index: int = 0
        self.peak_context_tokens: int = 0

    @property
    def active_segment(self) -> TITOSegment:
        if self._active_segment is None:
            raise RuntimeError("TITOTrajectoryBuilder.start() has not been called")
        return self._active_segment

    @property
    def current_prompt_tokens(self) -> list[int]:
        """Exact token IDs to feed to Tinker `SamplingClient.sample` for the next turn."""
        return list(self.active_segment.tokens)

    @property
    def current_context_tokens(self) -> int:
        return self.active_segment.total_tokens

    @property
    def current_turn_index(self) -> int:
        return self._turn_index

    def _update_peak(self) -> None:
        self.peak_context_tokens = max(self.peak_context_tokens, self.active_segment.total_tokens)

    def start(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Initialize Segment 0 from system prompt, tool declarations, and user prompt."""
        self._system_prompt = system_prompt
        self._user_prompt = user_prompt
        self._tools = list(tools) if tools else []
        self._sealed_segments = []
        self._turn_index = 0

        msg_list = chat.MessageList.from_openai_chat_dicts(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=self._tools or None,
        )
        spans, parser = self.renderer.render_for_completion(msg_list)
        prompt_tokens = _flatten_spans(spans)

        seg = TITOSegment(segment_index=0, folded_from_summary=False)
        seg.append_span(
            prompt_tokens,
            kind="prompt",
            turn_index=0,
            trainable=False,
        )
        self._active_segment = seg
        self._parser = parser
        self._history_messages = list(msg_list.messages)
        self._update_peak()
        return list(prompt_tokens)

    def append_assistant_turn(
        self,
        sampled_tokens: Sequence[int],
        sampled_logprobs: Sequence[float],
    ) -> ParsedAssistantTurn:
        """Append exact sampled Root assistant tokens (mask=1.0) and parse tool calls."""
        if not sampled_tokens:
            raise ValueError("sampled_tokens must be non-empty")
        if len(sampled_tokens) != len(sampled_logprobs):
            raise ValueError(
                f"sampled_tokens ({len(sampled_tokens)}) != sampled_logprobs ({len(sampled_logprobs)})"
            )

        seg = self.active_segment
        seg.append_span(
            sampled_tokens,
            kind="assistant",
            turn_index=self._turn_index,
            trainable=True,
            logprobs=sampled_logprobs,
        )
        parsed = parse_assistant_messages(self._parser, sampled_tokens, sampled_logprobs)
        if parsed.raw_messages:
            self._history_messages.extend(parsed.raw_messages)
        else:
            # Keep message history balanced on malformed turns while preserving exact prefix tokens
            decoded = self.renderer.tokenizer.decode(list(sampled_tokens))
            stub = chat.MessageList.from_openai_chat_dicts(
                [{"role": "assistant", "content": decoded[:1000]}]
            )
            self._history_messages.extend(stub.messages)
        self._update_peak()
        return parsed

    def mark_current_turn_unknown_tool(self) -> None:
        """Mark the active segment's current assistant turn as emitting an unknown tool name."""
        self.active_segment.unknown_tool_turn_indices.add(self._turn_index)

    def append_tool_responses(self, responses: Sequence[ToolResponsePayload]) -> list[int]:
        """Bridge one or more tool responses into the active TITO segment with mask=0.0.

        Bridges each response sequentially via `Inkling2.bridge_to_next_turn` so every
        individual tool stdout / tool error / subagent return carries its exact `SpanKind`
        while asserting strict prefix invariance (zero retokenization drift).
        """
        if not responses:
            return []

        seg = self.active_segment
        all_delta: list[int] = []
        for resp in responses:
            prev_tokens = list(seg.tokens)
            prefix_spans = [chat.TokenSpan(chat.EncodedTextTokenSpan(prev_tokens))]
            next_msg_list = chat.MessageList.from_openai_chat_dicts(
                [
                    {
                        "role": "tool",
                        "tool_call_id": resp.tool_call_id,
                        "name": resp.tool_name,
                        "content": resp.content,
                    }
                ]
            )
            full_spans, delta_spans, next_parser = self.renderer.bridge_to_next_turn(
                prefix_spans,
                chat.MessageList(self._history_messages),
                next_msg_list,
            )
            full_tokens = _flatten_spans(full_spans)
            delta_tokens = _flatten_spans(delta_spans)

            if full_tokens[: len(prev_tokens)] != prev_tokens or (
                full_tokens[len(prev_tokens) :] != delta_tokens
            ):
                raise RuntimeError(
                    "TITO prefix invariance violated during bridge_to_next_turn: "
                    f"len(prev)={len(prev_tokens)}, len(delta)={len(delta_tokens)}, "
                    f"len(full)={len(full_tokens)}"
                )

            seg.append_span(
                delta_tokens,
                kind=resp.span_kind,
                turn_index=self._turn_index,
                trainable=False,
            )
            self._history_messages.extend(next_msg_list.messages)
            self._parser = next_parser
            all_delta.extend(delta_tokens)

        self._turn_index += 1
        self._update_peak()
        return all_delta

    def append_user_message(self, content: str, *, kind: SpanKind = "prompt") -> list[int]:
        """Bridge a follow-up user/system harness message with mask=0.0 and strict TITO invariance."""
        seg = self.active_segment
        prev_tokens = list(seg.tokens)
        prefix_spans = [chat.TokenSpan(chat.EncodedTextTokenSpan(prev_tokens))]
        next_msg_list = chat.MessageList.from_openai_chat_dicts(
            [{"role": "user", "content": content}]
        )
        full_spans, delta_spans, next_parser = self.renderer.bridge_to_next_turn(
            prefix_spans,
            chat.MessageList(self._history_messages),
            next_msg_list,
        )
        full_tokens = _flatten_spans(full_spans)
        delta_tokens = _flatten_spans(delta_spans)
        if full_tokens[: len(prev_tokens)] != prev_tokens or (
            full_tokens[len(prev_tokens) :] != delta_tokens
        ):
            raise RuntimeError("TITO prefix invariance violated on user message bridge")

        seg.append_span(
            delta_tokens,
            kind=kind,
            turn_index=self._turn_index,
            trainable=False,
        )
        self._history_messages.extend(next_msg_list.messages)
        self._parser = next_parser
        self._turn_index += 1
        self._update_peak()
        return delta_tokens

    def fold_context(
        self,
        summary_text: str,
        *,
        active_repl_names: Sequence[str] | None = None,
    ) -> TITOSegment:
        """Seal the current pre-fold segment and open a clean post-fold TITO segment.

        Both the sealed pre-fold segment and the newly opened post-fold segment retain their
        exact rollout token IDs, sampling logprobs, and Root-only loss masks.
        """
        pre_fold = self.active_segment
        self._sealed_segments.append(pre_fold)

        repl_note = ""
        if active_repl_names:
            repl_note = (
                "\nActive persistent python_repl variables still in memory: "
                + ", ".join(active_repl_names)
            )
        continuation = (
            f"{self._user_prompt}\n\n"
            f"<compaction_summary>\n{summary_text.strip()}\n</compaction_summary>"
            f"{repl_note}\n\n"
            "Context was compacted to save space. Your persistent python_repl namespace and "
            "workspace files remain intact. Continue solving the task from here."
        )

        msg_list = chat.MessageList.from_openai_chat_dicts(
            [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": continuation},
            ],
            tools=self._tools or None,
        )
        spans, next_parser = self.renderer.render_for_completion(msg_list)
        post_prompt_tokens = _flatten_spans(spans)

        post_seg = TITOSegment(
            segment_index=len(self._sealed_segments),
            folded_from_summary=True,
        )
        post_seg.append_span(
            post_prompt_tokens,
            kind="compaction_summary",
            turn_index=self._turn_index,
            trainable=False,
        )
        self._active_segment = post_seg
        self._parser = next_parser
        self._history_messages = list(msg_list.messages)
        self._update_peak()
        return pre_fold

    def finalize(self) -> list[TITOSegment]:
        """Return all segments (pre-fold + post-fold) that contain at least one trainable token."""
        segments = [*self._sealed_segments]
        if self._active_segment is not None:
            segments.append(self._active_segment)
        return [seg for seg in segments if seg.has_trainable_tokens]

    def all_segments_including_empty(self) -> list[TITOSegment]:
        segments = [*self._sealed_segments]
        if self._active_segment is not None:
            segments.append(self._active_segment)
        return segments


def segment_to_datum(
    segment: TITOSegment,
    advantage: float,
    *,
    unknown_tool_turn_penalty: float = 0.0,
    turn_advantages: Mapping[int, float] | None = None,
) -> tinker.Datum:
    """Convert one `TITOSegment` into a right-shifted input / left-shifted target `tinker.Datum`.

    Shifted alignment (identical to single-turn `build_rl_datum`, generalized to interleaved turns):
        model_input[t]   = tokens[t]         for t = 0 .. N-2
        target_tokens[t] = tokens[t + 1]     for t = 0 .. N-2
        logprobs[t]      = sampling_logprobs[t + 1]   (0.0 where mask[t] == 0.0)
        mask[t]          = loss_mask[t + 1]           (1.0 strictly on Root assistant tokens)
        advantages[t]    = turn_advantages[span.turn_index] (when supplied for that turn) or
                           `advantage`, optionally clamped to `<= -unknown_tool_turn_penalty`
                           on turns in `unknown_tool_turn_indices`, and strictly `0.0` where mask == 0.0.
    """
    if len(segment.tokens) < 2:
        raise ValueError("TITOSegment must contain at least 2 tokens")
    if not (len(segment.tokens) == len(segment.sampling_logprobs) == len(segment.loss_mask)):
        raise ValueError("TITOSegment tokens, sampling_logprobs, and loss_mask must have equal length")

    model_input_tokens = segment.tokens[:-1]
    target_tokens = segment.tokens[1:]
    shifted_mask = [float(m) for m in segment.loss_mask[1:]]
    shifted_logprobs = [
        float(lp) if m > 0.0 else 0.0
        for lp, m in zip(segment.sampling_logprobs[1:], shifted_mask, strict=True)
    ]

    penalty = abs(float(unknown_tool_turn_penalty))
    has_per_turn = bool(turn_advantages) or (penalty > 0.0 and bool(segment.unknown_tool_turn_indices))
    if has_per_turn:
        per_tok_adv = [float(advantage)] * len(segment.tokens)
        for span in segment.tagged_spans:
            if not span.trainable:
                continue
            t_adv = (
                float(turn_advantages[span.turn_index])
                if (turn_advantages is not None and span.turn_index in turn_advantages)
                else float(advantage)
            )
            if penalty > 0.0 and span.turn_index in segment.unknown_tool_turn_indices:
                t_adv = min(t_adv, -penalty)
            for idx in range(span.start, span.end):
                per_tok_adv[idx] = t_adv
        shifted_advantages = [
            adv if m > 0.0 else 0.0
            for adv, m in zip(per_tok_adv[1:], shifted_mask, strict=True)
        ]
    else:
        shifted_advantages = [float(advantage) if m > 0.0 else 0.0 for m in shifted_mask]

    n = len(target_tokens)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(model_input_tokens),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=target_tokens, dtype="int64", shape=[n]),
            "logprobs": tinker.TensorData(data=shifted_logprobs, dtype="float32", shape=[n]),
            "advantages": tinker.TensorData(data=shifted_advantages, dtype="float32", shape=[n]),
            "mask": tinker.TensorData(data=shifted_mask, dtype="float32", shape=[n]),
        },
    )


def strip_mask(datum: tinker.Datum) -> tinker.Datum:
    """Return a copy of `datum` without the local-only `mask` tensor before sending to Tinker."""
    return tinker.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"},
    )


def prepare_datum_for_loss(datum: tinker.Datum, loss_fn: str) -> tinker.Datum:
    """Adapt local `mask` tensor for Tinker's built-in loss functions."""
    if loss_fn == "gspo":
        inputs = {k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"}
        if "mask" in datum.loss_fn_inputs:
            inputs["sequence_ratio_mask"] = datum.loss_fn_inputs["mask"]
        return tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs)
    return strip_mask(datum)
