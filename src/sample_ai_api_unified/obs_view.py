"""Filter captured events by customer and project, and total their spend.

The Observability screen renders what this module returns. Each tag filters
on its own: pick a customer, a project, both, or neither. Spend comes from the
per-call ``ai_api_call_cost`` events only; the request-level
``ai_api_request_cost`` event repeats the same dollars, so adding it in would
count every call twice.
"""

from __future__ import annotations

import shlex
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from rich.markup import escape

from .call_tags import SPECS, TagSpec

ANY = "*"  # filter value: every event
UNTAGGED = "-"  # filter value: events without this tag

INPUT = "ai_api_call_input"
OUTPUT = "ai_api_call_output"
ERROR = "ai_api_call_error"
CALL_COST = "ai_api_call_cost"
REQUEST_COST = "ai_api_request_cost"

SHORT_NAMES = {
    INPUT: "input",
    OUTPUT: "output",
    ERROR: "error",
    CALL_COST: "cost",
    REQUEST_COST: "request",
}

# (key, label, days back including today; None means every saved file)
PERIODS: tuple[tuple[str, str, int | None], ...] = (
    ("session", "this session", 0),
    ("today", "today", 1),
    ("week", "last 7 days", 7),
    ("all", "every saved day", None),
)

KINDS: tuple[tuple[str, str], ...] = (
    ("all", "all events"),
    ("calls", "calls"),
    ("cost", "cost"),
    ("errors", "errors"),
)

MAX_LINES = 200


def tag_value(event: Mapping[str, Any], tag: str) -> str:
    value = event.get(f"tag_{tag}")
    return "" if value is None else str(value)


def matches(event: Mapping[str, Any], filters: Mapping[str, str]) -> bool:
    """True when the event passes every tag filter."""
    for tag, wanted in filters.items():
        if wanted == ANY:
            continue
        have = tag_value(event, tag)
        if wanted == UNTAGGED:
            if have:
                return False
        elif have != wanted:
            return False
    return True


def of_kind(event: Mapping[str, Any], kind: str) -> bool:
    name = event.get("event_name")
    if kind == "calls":
        return name in (INPUT, OUTPUT, ERROR)
    if kind == "cost":
        return name in (CALL_COST, REQUEST_COST)
    if kind == "errors":
        return name == ERROR or (name == CALL_COST and event.get("outcome") == "error")
    return True


def seen_values(events: Iterable[Mapping[str, Any]], tag: str) -> list[str]:
    """Every value of ``tag`` in the events, in first-seen order."""
    found: list[str] = []
    for event in events:
        value = tag_value(event, tag)
        if value and value not in found:
            found.append(value)
    return found


def _usd(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return Decimal(0)


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@dataclass
class Totals:
    calls: int = 0
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: Decimal = Decimal(0)
    #: Calls priced from an estimate of their tokens, such as a stream the
    #: caller stopped before the provider reported its usage.
    estimated: int = 0

    def add(self, event: Mapping[str, Any]) -> None:
        name = event.get("event_name")
        if name in (OUTPUT, ERROR):
            # One output or error event per provider call (each retry or
            # fallback attempt is its own call).
            self.calls += 1
        if name == ERROR:
            self.errors += 1
        if name == CALL_COST:
            self.input_tokens += _int(event.get("input_tokens"))
            self.output_tokens += _int(event.get("output_tokens"))
            self.usd += _usd(event.get("usd_cost"))
            self.estimated += bool(event.get("estimated"))


def totals_by(events: Iterable[Mapping[str, Any]], tag: str) -> dict[str, Totals]:
    """Totals per value of ``tag``; the key "" holds the events without it."""
    table: dict[str, Totals] = {}
    for event in events:
        table.setdefault(tag_value(event, tag), Totals()).add(event)
    return table


def overall(events: Iterable[Mapping[str, Any]]) -> Totals:
    total = Totals()
    for event in events:
        total.add(event)
    return total


# ── rendering ────────────────────────────────────────────────────────


def money(value: Decimal) -> str:
    return f"${value:.6f}"


def _cell(text: str, width: int) -> str:
    text = text.replace("\n", " ")
    if len(text) > width:
        text = text[: width - 1] + "…"
    return text.ljust(width)


def _spend_table(spec: TagSpec, table: dict[str, Totals]) -> list[str]:
    name_width = max([len(spec.label), 9] + [len(k) for k in table])
    name_width = min(name_width, 24)
    header = (
        f"  {_cell(spec.label, name_width)}  {'calls':>5}  {'errors':>6}"
        f"  {'tokens in':>9}  {'tokens out':>10}  {'USD':>10}"
    )
    lines = [f"[b]Spend by {spec.label}[/b]", f"[dim]{escape(header)}[/dim]"]
    # Named values first, largest spend first; untagged calls last.
    named = sorted((k for k in table if k), key=lambda k: (-table[k].usd, k))
    for key in named + ([""] if "" in table else []):
        row = table[key]
        label = key or f"(no {spec.label})"
        text = (
            f"  {_cell(label, name_width)}  {row.calls:>5}  {row.errors:>6}"
            f"  {row.input_tokens:>9}  {row.output_tokens:>10}  {money(row.usd):>10}"
        )
        lines.append(f"[dim]{escape(text)}[/dim]" if not key else escape(text))
    return lines


def _when(event: Mapping[str, Any], with_date: bool) -> str:
    stamp = event.get("logged_at") or event.get("event_time_utc") or ""
    try:
        moment = datetime.fromisoformat(str(stamp)).astimezone()
    except ValueError:
        return str(stamp)[:14]
    return moment.strftime("%m-%d %H:%M:%S" if with_date else "%H:%M:%S")


def detail(event: Mapping[str, Any]) -> str:
    """The one-line summary of an event's numbers."""
    name = event.get("event_name")
    if name == INPUT:
        chars = event.get("prompt_char_count")
        return f"{chars} chars" if chars is not None else ""
    if name == OUTPUT:
        parts = []
        if event.get("input_token_count") is not None:
            parts.append(f"{event.get('input_token_count')}/{event.get('output_token_count')} tok")
        elapsed = event.get("provider_elapsed_ms")
        if elapsed is not None:
            parts.append(f"{float(elapsed):.0f} ms")
        return " · ".join(parts)
    if name == ERROR:
        status = event.get("status_code")
        return " ".join(str(p) for p in (event.get("error_type"), status) if p)
    if name == CALL_COST:
        text = money(_usd(event.get("usd_cost")))
        if event.get("outcome") == "error":
            text += " (failed call)"
        if event.get("estimated"):
            text += " (estimated: the stream stopped early)"
        return text
    if name == REQUEST_COST:
        text = f"total {money(_usd(event.get('total_usd')))}"
        estimated = _int(event.get("estimated_calls"))
        return text + (f" ({estimated} estimated)" if estimated else "")
    return ""


def model_of(event: Mapping[str, Any]) -> str:
    """The model an event names; a request names it as ``engine:model``."""
    model = event.get("model_name") or event.get("model")
    if model:
        return str(model)
    served_by = str(event.get("served_by") or "")
    return served_by.split(":", 1)[-1]


def column_widths(events: Iterable[Mapping[str, Any]]) -> list[int]:
    """Widths for the customer, project, and model columns, sized to the values."""
    widths = [1, 1, 1]
    for event in events:
        values = (*(tag_value(event, spec.tag) for spec in SPECS), model_of(event))
        for index, value in enumerate(values):
            widths[index] = max(widths[index], len(value))
    return [min(width, 24) for width in widths]


def event_line(event: Mapping[str, Any], with_date: bool, widths: list[int]) -> str:
    name = str(event.get("event_name") or "")
    cells = [
        _when(event, with_date),
        _cell(tag_value(event, SPECS[0].tag) or "—", widths[0]),
        _cell(tag_value(event, SPECS[1].tag) or "—", widths[1]),
        _cell(SHORT_NAMES.get(name, name), 7),
        _cell(model_of(event), widths[2]),
        detail(event),
    ]
    text = escape("  ".join(cells).rstrip())
    if name == ERROR or (name == CALL_COST and event.get("outcome") == "error"):
        return f"[red]{text}[/red]"
    if name in (CALL_COST, REQUEST_COST):
        return f"[green]{text}[/green]"
    return text


def jq_filter(filters: Mapping[str, str]) -> str:
    """The ``jq`` select() that applies the same tag filters to the JSON-lines log."""
    clauses = []
    for tag, wanted in filters.items():
        if wanted == ANY:
            continue
        if wanted == UNTAGGED:
            clauses.append(f".tag_{tag} == null")
        else:
            clauses.append(f'.tag_{tag} == "{wanted}"')
    return f"select({' and '.join(clauses)})" if clauses else "."


def describe_filters(filters: Mapping[str, str]) -> str:
    parts = []
    for spec in SPECS:
        wanted = filters.get(spec.tag, ANY)
        if wanted == ANY:
            parts.append(f"any {spec.label}")
        elif wanted == UNTAGGED:
            parts.append(f"no {spec.label}")
        else:
            parts.append(f"{spec.label} {wanted}")
    return " · ".join(parts)


def render(
    events: list[Mapping[str, Any]],
    filters: Mapping[str, str],
    kind: str,
    *,
    with_date: bool = False,
    jsonl: Path | None = None,
    warnings: Iterable[str] = (),
) -> str:
    """Rich markup for the screen: warnings, both spend tables, then the events.

    The spend tables cover every event that passes the tag filters; the event
    kind narrows only the list of events below them.
    """
    lines = [f"[yellow]{escape(w)}[/yellow]" for w in warnings]
    if lines:
        lines.append("")
    picked = [event for event in events if matches(event, filters)]
    total = overall(picked)
    lines.append(
        f"[b]{escape(describe_filters(filters))}[/b]  "
        f"{total.calls} calls · {total.errors} errors · {money(total.usd)}"
        + (f" ({total.estimated} estimated)" if total.estimated else "")
    )
    if not picked:
        lines += [
            "",
            "No events match. Pick a customer and a project in the sidebar, then send "
            "a prompt on any screen; its events land here.",
        ]
        return "\n".join(lines)
    for spec in SPECS:
        lines += [""] + _spend_table(spec, totals_by(picked, spec.tag))

    shown = [event for event in picked if of_kind(event, kind)]
    newest = list(reversed(shown))[:MAX_LINES]
    heading = f"[b]Events[/b] [dim]newest first · {len(shown)} shown"
    if len(shown) > MAX_LINES:
        heading += f", the latest {MAX_LINES} listed"
    lines += ["", heading + "[/dim]"]
    widths = column_widths(newest)
    lines += [event_line(event, with_date, widths) for event in newest] or [
        "[dim]None of this kind.[/dim]"
    ]

    if jsonl is not None:
        command = f"jq -c {shlex.quote(jq_filter(filters))} {jsonl}"
        lines += [
            "",
            "[dim]The same filter on the saved log, from a terminal:[/dim]",
            f"[dim]  {escape(command)}[/dim]",
        ]
    return "\n".join(lines)
