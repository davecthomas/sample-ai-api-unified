"""The lines under an answer that say how the library served it.

``summary`` reads the envelope that ``AIPromptResult``, ``AITurnResult``, and
``AIStructuredOutputResult`` share: the engine and model that answered, a
model pin or router tier, tokens, cost, a response-cache hit, how thinking and
temperature were applied, guardrail flags, and any fallback the call took.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from rich.markup import escape


def _value(item: Any) -> str:
    """An enum's value, or the item itself as text."""
    return str(getattr(item, "value", item))


def _usd(amount: Decimal | float | None) -> str:
    return "unpriced" if amount is None else f"${amount:.6f}"


def _tokens(usage: Any) -> str:
    text = f"{usage.input_tokens or 0:,} in / {usage.output_tokens or 0:,} out tokens"
    if usage.cached_input_tokens:
        text += f" ({usage.cached_input_tokens:,} cached)"
    if usage.reasoning_tokens:
        text += f", {usage.reasoning_tokens:,} reasoning"
    return text


def _thinking(resolution: Any) -> str:
    """How the requested thinking level was applied, or "" when nothing was
    asked for or it applied as asked."""
    if resolution is None or resolution.exact:
        return ""
    applied = resolution.applied.value if resolution.applied else "none"
    reason = f" ({resolution.reason})" if resolution.reason else ""
    return f"thinking {resolution.requested.value} applied as {applied}{reason}"


def _temperature(resolution: Any) -> str:
    """How a requested temperature was applied, or "" when none was asked for
    or it applied as asked."""
    if resolution is None or resolution.requested is None:
        return ""
    if resolution.applied == resolution.requested:
        return ""
    applied = "none" if resolution.applied is None else f"{resolution.applied:g}"
    reason = f" ({resolution.reason})" if resolution.reason else ""
    return f"temperature {resolution.requested:g} applied as {applied}{reason}"


def _fallback(report: Any) -> str:
    """Which attempts failed before the one that answered, or ""."""
    if report is None:
        return ""
    failed = [call for call in report.calls if call.role == "attempt" and not call.served]
    if not failed:
        return ""
    reasons = ", ".join(
        f"{call.provider_engine}:{call.model} ({_value(call.fallback_reason or call.error_type)})"
        for call in failed
    )
    return f"fell back after {reasons}"


def summary(result: Any) -> str:
    """Rich markup: two dim lines, then a yellow fallback line when one ran."""
    served = [f"{result.provider_engine or result.provider} · {result.model_name}"]
    if result.model_pin:
        served.append(f"pinned to {result.model_pin}")
    if result.route_tier:
        served.append(f"router tier {result.route_tier} by {result.route_method}")
    report = result.cost
    served.append(_tokens(result.usage))
    served.append(_usd(report.total_usd if report else None))
    details = []
    if result.cache_hit:
        saved = f", saved {_usd(result.usd_saved)}" if result.usd_saved else ""
        details.append(f"response cache hit{saved}")
    # AIPromptResult has no temperature: send_prompt takes none.
    for note in (_thinking(result.thinking), _temperature(getattr(result, "temperature", None))):
        if note:
            details.append(note)
    if result.guardrail_flags:
        details.append("guardrail flags: " + ", ".join(result.guardrail_flags))
    if report is not None:
        details.append(f"request {report.request_id}")
    text = "[dim]" + escape(" · ".join(served))
    if details:
        text += "\n" + escape(" · ".join(details))
    text += "[/dim]"
    fallback = _fallback(report)
    if fallback:
        text += f"\n[yellow]{escape(fallback)}[/yellow]"
    return text
