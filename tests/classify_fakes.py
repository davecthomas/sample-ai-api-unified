"""Fakes for the classification tests: a classifier and a picture describer."""

from __future__ import annotations

import threading
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Callable


def result(question_type: str, **fields: Any) -> Any:
    """A real AIClassificationResult, so the renderer sees the library's model."""
    from ai_api_unified import AIClassificationResult, AITokenUsage

    fields.setdefault("usage", AITokenUsage(input_tokens=100, output_tokens=0))
    fields.setdefault("latency_ms", 42.0)
    return AIClassificationResult(question_type=question_type, **fields)


class FakePricing:
    """A rate of one micro-dollar per input token."""

    def compute_token_cost(self, *, input_tokens: int, output_tokens: int = 0) -> Decimal:
        return Decimal("0.000001") * input_tokens


class FakeClassifier:
    """Answers from ``answer(kind, text, options)``; records every call."""

    def __init__(
        self,
        answer: Callable[[str, str, list], Any] | None = None,
        *,
        kinds: tuple[str, ...] = ("choice", "predicate", "score"),
        native: bool = True,
        model_name: str = "fake-model",
        pricing: Any = None,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self.timeouts: list[float | None] = []
        self._lock = threading.Lock()
        self._answer = answer or self._default
        self._native = native
        self.model_name = model_name
        self.capabilities = SimpleNamespace(
            supports_choice="choice" in kinds,
            supports_predicate="predicate" in kinds,
            supports_score="score" in kinds,
            pricing=pricing if pricing is not None else FakePricing(),
        )

    def _default(self, kind: str, text: str, options: list) -> Any:
        if kind == "choice":
            values = [o.value for o in options]
            if not self._native:
                return result("choice", choice=values[0])
            probabilities = {
                v: (0.9 if i == 0 else 0.1 / (len(values) - 1)) for i, v in enumerate(values)
            }
            return result("choice", choice=values[0], confidence=0.9, probabilities=probabilities)
        if kind == "predicate":
            if not self._native:
                return result("predicate", probability=1.0)
            return result("predicate", probability=0.75, confidence=0.75)
        labels = [o.label for o in options]
        return result(
            "score", choice=labels[-1], score=1.0, confidence=0.8 if self._native else None
        )

    def _call(self, kind: str, text: str, options: list) -> Any:
        with self._lock:
            self.calls.append((kind, text))
        return self._answer(kind, text, options)

    def classify_choice(self, text, choices, *, instructions=None, request_timeout_seconds=None):
        self.timeouts.append(request_timeout_seconds)
        return self._call("choice", text, choices)

    def classify_predicate(self, text, *, instructions, request_timeout_seconds=None):
        self.timeouts.append(request_timeout_seconds)
        return self._call("predicate", text, [])

    def classify_score(self, text, levels, *, instructions=None, request_timeout_seconds=None):
        self.timeouts.append(request_timeout_seconds)
        return self._call("score", text, levels)


class FakeDescriber:
    """A completions client whose conversation turn describes a picture."""

    def __init__(self, text: str = "Three lamps; the top one is lit red.", fail: bool = False):
        self.text = text
        self.fail = fail
        self.calls = 0
        self._lock = threading.Lock()

    def send_conversation(
        self, system_prompt, messages, *, max_response_tokens=None, request_timeout_seconds=None
    ):
        with self._lock:
            self.calls += 1
        if self.fail:
            raise RuntimeError("the describer is down")
        return SimpleNamespace(text=self.text, cost=SimpleNamespace(total_usd=Decimal("0.002")))


def QuotaError(message: str) -> Exception:
    """The library's error for an account out of credits."""
    from ai_api_unified import AiProviderRequestError
    from ai_api_unified.ai_provider_exceptions import AiFallbackReason

    return AiProviderRequestError(
        message, status_code=429, fallback_reason=AiFallbackReason.QUOTA_EXHAUSTED
    )
