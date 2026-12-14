"""Token accounting and hard dollar budget guardrails for multi-turn Inkling-2-Mini RLVR runs."""

from __future__ import annotations

from dataclasses import dataclass


class BudgetExceededError(RuntimeError):
    """Raised when cumulative estimated spend exceeds the configured budget cap."""


@dataclass(frozen=True)
class Pricing:
    """USD per 1M tokens for Tinker Inkling-2-Mini tiers.

    Defaults to `thinkingmachines/Inkling-2-Mini:peft:262144` (256K train / 1M sample):
    - Uncached prefill: $0.15 / 1M
    - Cached prefill:   $0.015 / 1M (TITO multi-turn prefix reuse)
    - Sample:           $0.50 / 1M
    - Train (256K):     $1.50 / 1M
    """

    prefill_per_m: float = 0.15
    cached_prefill_per_m: float = 0.015
    sample_per_m: float = 0.50
    train_per_m: float = 1.50


INKLING2_MINI_64K_PRICING = Pricing(
    prefill_per_m=0.15,
    cached_prefill_per_m=0.015,
    sample_per_m=0.50,
    train_per_m=0.75,
)

INKLING2_MINI_256K_PRICING = Pricing(
    prefill_per_m=0.15,
    cached_prefill_per_m=0.015,
    sample_per_m=0.50,
    train_per_m=1.50,
)

INKLING2_MINI_FREE_PRICING = Pricing(
    prefill_per_m=0.0,
    cached_prefill_per_m=0.0,
    sample_per_m=0.0,
    train_per_m=0.0,
)


@dataclass
class BudgetTracker:
    """Tracks token volume and estimated USD spend across rollouts, training, ref scoring, and eval."""

    max_dollars: float
    pricing: Pricing = INKLING2_MINI_256K_PRICING

    prefill_tokens: int = 0
    cached_prefill_tokens: int = 0
    sample_tokens: int = 0
    train_tokens: int = 0
    ref_tokens: int = 0
    eval_prefill_tokens: int = 0
    eval_cached_prefill_tokens: int = 0
    eval_sample_tokens: int = 0

    _step_cost_baseline: float = 0.0

    def __post_init__(self) -> None:
        if self.max_dollars <= 0.0:
            raise ValueError("max_dollars must be positive")

    def begin_step(self) -> None:
        self._step_cost_baseline = self.total_cost_usd

    def record_rollout(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> None:
        self.prefill_tokens += int(prompt_tokens)
        self.cached_prefill_tokens += int(cached_prompt_tokens)
        self.sample_tokens += int(completion_tokens)

    def record_train(self, *, total_tokens: int) -> None:
        self.train_tokens += int(total_tokens)

    def record_ref(self, *, total_tokens: int) -> None:
        self.ref_tokens += int(total_tokens)

    def record_eval(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> None:
        self.eval_prefill_tokens += int(prompt_tokens)
        self.eval_cached_prefill_tokens += int(cached_prompt_tokens)
        self.eval_sample_tokens += int(completion_tokens)

    @property
    def total_cost_usd(self) -> float:
        all_uncached_prefill = self.prefill_tokens + self.ref_tokens + self.eval_prefill_tokens
        all_cached_prefill = self.cached_prefill_tokens + self.eval_cached_prefill_tokens
        all_sample = self.sample_tokens + self.eval_sample_tokens
        return (
            (all_uncached_prefill / 1_000_000.0) * self.pricing.prefill_per_m
            + (all_cached_prefill / 1_000_000.0) * self.pricing.cached_prefill_per_m
            + (all_sample / 1_000_000.0) * self.pricing.sample_per_m
            + (self.train_tokens / 1_000_000.0) * self.pricing.train_per_m
        )

    @property
    def step_cost_usd(self) -> float:
        return self.total_cost_usd - self._step_cost_baseline

    def check_budget(self) -> None:
        if self.total_cost_usd >= self.max_dollars:
            raise BudgetExceededError(
                f"Estimated spend ${self.total_cost_usd:.2f} reached cap ${self.max_dollars:.2f}"
            )

    def metrics(self) -> dict[str, float | int]:
        return {
            "cost/step_usd": self.step_cost_usd,
            "cost/cumulative_usd": self.total_cost_usd,
            "cost/prefill_tokens": self.prefill_tokens,
            "cost/cached_prefill_tokens": self.cached_prefill_tokens,
            "cost/sample_tokens": self.sample_tokens,
            "cost/train_tokens": self.train_tokens,
            "cost/ref_tokens": self.ref_tokens,
        }
