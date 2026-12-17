"""The lines under an answer that say how the library served it.

``summary`` reads the envelope that ``AIPromptResult``, ``AITurnResult``, and
``AIStructuredOutputResult`` share: the engine and model that answered, a
model pin or router tier, tokens, cost, a response-cache hit, how thinking and
temperature were applied, guardrail flags, and any fallback the call took.

Prompt and turn results also carry the built-in tools the provider ran: how
often each ran, the fee, and the kinds with no price on record, which the
cost leaves out. Then each tool call's input and output, the files it
returned, and the sources the answer cites.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from rich.markup import escape

#: How much of a tool call's input or output to show.
CALL_TEXT_LIMIT = 400


def _value(item: Any) -> str:
    """An enum's value, or the item itself as text."""
    return str(getattr(item, "value", item))


def usd(amount: Decimal | float | None) -> str:
    """A dollar amount to six places, or "unpriced"."""
    return "unpriced" if amount is None else f"${amount:.6f}"


def _total(report: Any) -> str:
    """The request's cost, noting the calls it could not price, so a total
    that leaves some out does not read as complete."""
    if report is None:
        return usd(None)
    notes = [
        f"{count} {label}"
        for count, label in (
            (report.unpriced_calls, "unpriced"),
            (report.estimated_calls, "estimated"),
        )
        if count
    ]
    return usd(report.total_usd) + (f" ({', '.join(notes)})" if notes else "")


#: The cache-write counts on AITokenUsage: Anthropic's 5-minute and 1-hour
#: writes, and OpenAI's 30-minute and 12-hour ones. Each is part of input.
CACHE_WRITE_FIELDS = (
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "cache_write_30m_tokens",
    "cache_write_12h_tokens",
)


def _tokens(usage: Any) -> str:
    text = f"{usage.input_tokens or 0:,} in / {usage.output_tokens or 0:,} out tokens"
    cache = []
    if usage.cached_input_tokens:
        cache.append(f"{usage.cached_input_tokens:,} cached")
    written = sum(getattr(usage, field) or 0 for field in CACHE_WRITE_FIELDS)
    if written:
        cache.append(f"{written:,} written to cache")
    if cache:
        text += f" ({', '.join(cache)})"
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


def _label(kind: Any) -> str:
    return _value(kind).replace("_", " ")


def _builtin_tools(uses: dict[str, int], report: Any) -> str:
    """How many times each built-in tool ran, the fee the cost includes, and
    the kinds the cost leaves out for want of a price, or ""."""
    if not uses:
        return ""
    text = ", ".join(f"{_label(kind)} ×{count}" for kind, count in uses.items())
    if report is None:
        return text
    if report.builtin_tool_usd:
        text += f", tool fee {usd(report.builtin_tool_usd)} in the cost"
    unpriced = sorted(
        {_label(kind) for call in report.calls for kind in call.builtin_tool_unpriced}
    )
    if unpriced:
        text += f", no price on record for {', '.join(unpriced)}, so the cost leaves it out"
    return text


def call_text(value: Any) -> str:
    """A tool call's input or output as text, cut to ``CALL_TEXT_LIMIT``."""
    if isinstance(value, dict) and len(value) == 1:
        value = next(iter(value.values()))
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.strip()
    if len(text) > CALL_TEXT_LIMIT:
        text = text[: CALL_TEXT_LIMIT - 1] + "…"
    return text


def _indented(text: str, prefix: str) -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def _tool_calls(calls: list[Any], saved: dict[tuple[int, int], Path]) -> str:
    """Each built-in tool call: its input, its output, and its files."""
    lines = ["Tool calls:"]
    pad = "     "
    for number, call in enumerate(calls, start=1):
        status = "" if call.ok else " (failed)"
        lines.append(f"  {number}. {_label(call.kind)}{status}")
        if call.input:
            lines.append(_indented(call_text(call.input), pad))
        if call.output:
            lines.append(pad + "output:")
            lines.append(_indented(call_text(call.output), pad + "  "))
        for index, file in enumerate(call.files):
            path = saved.get((number - 1, index))
            if path is not None:
                lines.append(f"{pad}file saved to {path}")
            elif file.file_id:
                container = f" in container {file.container_id}" if file.container_id else ""
                lines.append(f"{pad}file {file.file_id}{container}, kept by the provider")
    return "\n".join(lines)


def _sources(sources: list[Any]) -> str:
    lines = []
    for number, source in enumerate(sources, start=1):
        lines.append(f"  {number}. {source.title or source.url}")
        if source.title:
            lines.append(f"     {source.url}")
    return "Sources:\n" + "\n".join(lines)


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


def summary(result: Any, saved: dict[tuple[int, int], Path] | None = None) -> str:
    """Rich markup: two dim lines, then a yellow fallback line when one ran,
    then the built-in tool calls and sources. ``saved`` maps a returned file
    to where ``builtin_tools.save_files`` wrote it."""
    served = [f"{result.provider_engine or result.provider} · {result.model_name}"]
    if result.model_pin:
        served.append(f"pinned to {result.model_pin}")
    if result.route_tier:
        served.append(f"router tier {result.route_tier} by {result.route_method}")
    report = result.cost
    served.append(_tokens(result.usage))
    served.append(_total(report))
    details = []
    if result.cache_hit:
        saving = f", saved {usd(result.usd_saved)}" if result.usd_saved else ""
        details.append(f"response cache hit{saving}")
    # AIPromptResult has no temperature: send_prompt takes none.
    for note in (_thinking(result.thinking), _temperature(getattr(result, "temperature", None))):
        if note:
            details.append(note)
    # Structured results have no built-in tools: structured calls refuse them.
    uses = getattr(result, "builtin_tool_uses", None) or {}
    builtin = _builtin_tools(uses, report)
    if builtin:
        details.append(builtin)
    container = getattr(result, "container_id", None)
    if container:
        details.append(f"code ran in container {container}")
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
    calls = getattr(result, "builtin_tool_calls", None) or []
    if (uses or calls) and not (result.text or "").strip():
        text += (
            "\n[yellow]The answer is empty. A tool run can use up the token limit: "
            "raise max tokens and send it again.[/yellow]"
        )
    return text + _calls_and_sources(result, saved)


def _calls_and_sources(result: Any, saved: dict[tuple[int, int], Path] | None) -> str:
    text = ""
    calls = getattr(result, "builtin_tool_calls", None) or []
    if calls:
        text += "\n\n" + escape(_tool_calls(calls, saved or {}))
    sources = getattr(result, "sources", None) or []
    if sources:
        text += "\n\n" + escape(_sources(sources))
    return text


def stream_summary(stream: Any, saved: dict[tuple[int, int], Path] | None = None) -> str:
    """Rich markup for a streamed prompt's built-in tools, read from the
    ``AIPromptStream`` after its last piece. A stream has no cost report, so
    there is no fee. "" when there is nothing to show."""
    uses = getattr(stream, "builtin_tool_uses", None) or {}
    text = ""
    if uses:
        text = "[dim]" + escape(", ".join(f"{_label(k)} ×{n}" for k, n in uses.items())) + "[/dim]"
    return (text + _calls_and_sources(stream, saved)).strip("\n")
