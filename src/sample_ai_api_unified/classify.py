"""Runs classification cases: the non-UI half of the Classification screen.

The screen calls ``run_case`` for one engine and ``compare_case`` for every
engine with credentials, then renders the outcome with ``render_run`` or
``render_compare``. Tests replace ``build_classifier`` and
``build_describer`` with fakes, so nothing here needs a network.
"""

from __future__ import annotations

import contextvars
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable

from rich.markup import escape

from . import call_tags, catalog, state
from .classification_cases import KIND_LABELS, Case, Item

CAPABILITY = "classification"
MAX_WORKERS = 4
DESCRIBE_MAX_TOKENS = 300
# Per-call deadlines, so one stalled provider call becomes an error on its item
# instead of holding up the whole case (or every engine in Compare).
CLASSIFY_TIMEOUT_SECONDS = 30.0
DESCRIBE_TIMEOUT_SECONDS = 60.0
DESCRIBE_SYSTEM_PROMPT = (
    "You describe pictures plainly and precisely for another model, which will "
    "answer a question from your description alone. Use at most three short "
    "sentences of plain text, with no headings, lists, or formatting."
)

# The engines Compare tries, in order: the three built for classification,
# then one structured-output engine per provider.
COMPARE_ENGINES: tuple[str, ...] = (
    "google-gemini-decisions",
    "openai-decisions",
    "jev",
    "claude",
    "google-gemini",
    "openai",
)

# The engine picked when CLASSIFIER_ENGINE is unset: the first with credentials.
DEFAULT_ENGINE_ORDER: tuple[str, ...] = COMPARE_ENGINES


# ── engines ─────────────────────────────────────────────────────────


def engine_unready(selector: str) -> str | None:
    """Why ``selector`` cannot run here, or None when its credentials are set."""
    if selector == "google-gemini-decisions":
        # Vertex AI does not serve the Decisions API, so this engine reads the
        # API key even when GOOGLE_AUTH_METHOD is service_account.
        if not os.environ.get("GOOGLE_GEMINI_API_KEY", "").strip():
            return "needs GOOGLE_GEMINI_API_KEY"
        return None
    provider = catalog.provider_for_engine(CAPABILITY, selector)
    if provider is not None and not catalog.provider_configured(provider):
        return f"no {provider.label} credentials"
    return None


def pick_default_engine() -> str | None:
    """The first engine in DEFAULT_ENGINE_ORDER whose credentials are set."""
    for selector in DEFAULT_ENGINE_ORDER:
        if engine_unready(selector) is None:
            return selector
    return None


def default_model(selector: str) -> str:
    engine = catalog.engine_for(CAPABILITY, selector)
    return engine.default_model if engine else ""


def build_classifier(engine: str, model: str) -> Any:
    """The library's classifier client for ``engine`` and ``model``."""
    from ai_api_unified import AIFactory

    return AIFactory.get_ai_classifier_client(classifier_engine=engine, model_name=model or None)


def build_describer() -> Any:
    """The completions client that describes pictures."""
    from ai_api_unified import AIFactory

    return AIFactory.get_ai_completions_client()


def supports(client: Any, kind: str) -> bool:
    return bool(getattr(client.capabilities, f"supports_{kind}", False))


# ── results ─────────────────────────────────────────────────────────


@dataclass
class Description:
    text: str
    usd: Decimal | None


@dataclass
class ItemOutcome:
    item: Item
    result: Any = None
    usd: Decimal | None = None
    description: Description | None = None
    error: BaseException | None = None


@dataclass
class CaseRun:
    case: Case
    engine: str
    model: str
    outcomes: list[ItemOutcome] = field(default_factory=list)
    # Why this engine did not run, for Compare.
    skipped: str = ""
    seconds: float = 0.0


# ── describing pictures ─────────────────────────────────────────────

_descriptions: dict[tuple[str, ...], Description] = {}
_descriptions_lock = threading.Lock()


def clear_description_cache() -> None:
    with _descriptions_lock:
        _descriptions.clear()


def describe(item: Item, prompt: str) -> Description:
    """What the completions engine sees in the item's picture.

    Descriptions are kept for the session per picture, prompt, and completions
    model, so re-running a case or comparing engines pays for each once.
    """
    path = item.image_path
    if path is None:
        raise ValueError(f"{item.label} has no picture")
    key = (
        str(path),
        prompt,
        state.current_engine("completions"),
        state.current_model("completions"),
    )
    with _descriptions_lock:
        cached = _descriptions.get(key)
    if cached is not None:
        return Description(cached.text, Decimal(0))
    from ai_api_unified import media_part

    client = build_describer()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                media_part(path.read_bytes(), "image/png"),
            ],
        }
    ]
    turn = with_deadline(
        lambda **deadline: client.send_conversation(
            DESCRIBE_SYSTEM_PROMPT, messages, max_response_tokens=DESCRIBE_MAX_TOKENS, **deadline
        ),
        DESCRIBE_TIMEOUT_SECONDS,
    )
    cost = getattr(turn, "cost", None)
    found = Description((turn.text or "").strip(), cost.total_usd if cost else None)
    with _descriptions_lock:
        _descriptions[key] = found
    return found


# ── classifying ─────────────────────────────────────────────────────


def with_deadline(call: Callable[..., Any], seconds: float) -> Any:
    """``call(request_timeout_seconds=seconds)``, or ``call()`` on an engine
    that cannot take a per-call timeout (Bedrock: boto3 has none), which the
    library reports as AiProviderCapabilityUnsupportedError."""
    try:
        from ai_api_unified import AiProviderCapabilityUnsupportedError
    except ImportError:
        return call()
    try:
        return call(request_timeout_seconds=seconds)
    except AiProviderCapabilityUnsupportedError:
        return call()


def ask(client: Any, case: Case, text: str) -> Any:
    """One classification call, of the case's kind, with a deadline."""
    from ai_api_unified import AIClassificationChoice, AIClassificationLevel

    if case.kind == "choice":
        choices = [
            AIClassificationChoice(value=o.value, description=o.description) for o in case.options
        ]
        call = lambda **deadline: client.classify_choice(  # noqa: E731
            text, choices, instructions=case.question, **deadline
        )
    elif case.kind == "predicate":
        call = lambda **deadline: client.classify_predicate(  # noqa: E731
            text, instructions=case.question, **deadline
        )
    else:
        levels = [
            AIClassificationLevel(label=o.value, description=o.description) for o in case.options
        ]
        call = lambda **deadline: client.classify_score(  # noqa: E731
            text, levels, instructions=case.question, **deadline
        )
    return with_deadline(call, CLASSIFY_TIMEOUT_SECONDS)


def call_cost(client: Any, result: Any) -> Decimal | None:
    """The call's price from the engine's per-token rates, or None if unpriced."""
    if getattr(result, "cache_hit", False):
        return Decimal(0)
    pricing = getattr(client.capabilities, "pricing", None)
    if pricing is None:
        return None
    usage = result.usage
    try:
        return pricing.compute_token_cost(
            input_tokens=usage.input_tokens or 0, output_tokens=usage.output_tokens or 0
        )
    except Exception:  # noqa: BLE001 - a price the registry cannot compute is unpriced
        return None


def _tagged(case: Case, engine: str, call: Callable[[], Any]) -> Callable[[], Any]:
    """``call`` under this screen's observability context, in a copied context,
    so a worker thread never carries the tags onto another call. The context
    keeps the customer and project tags already set (``call_tags``)."""

    def run() -> Any:
        from ai_api_unified.middleware import reset_observability_context

        token = call_tags.set_context(
            caller_id="sample-app",
            session_id="tui",
            workflow_id="classification",
            tags={"screen": "classification", "case": case.key, "engine": engine},
        )
        try:
            return call()
        finally:
            reset_observability_context(token)

    context = contextvars.copy_context()
    return lambda: context.run(run)


def describe_all(case: Case, items: list[Item]) -> dict[int, Description | BaseException]:
    """Descriptions for the items with pictures, keyed by item index."""
    jobs = {index: item for index, item in enumerate(items) if item.image}
    if not jobs:
        return {}
    found: dict[int, Description | BaseException] = {}

    def one(index: int) -> None:
        try:
            found[index] = _tagged(case, "describe", lambda: describe(jobs[index], case.describe))()
        except Exception as error:  # noqa: BLE001 - reported on the item
            found[index] = error

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        # propagate: pool threads start with an empty context, which would
        # drop the customer and project tags.
        list(pool.map(call_tags.propagate(one), jobs))
    return found


def _classify_items(
    client: Any,
    case: Case,
    engine: str,
    items: list[Item],
    descriptions: dict[int, Description | BaseException],
) -> list[ItemOutcome]:
    outcomes = [ItemOutcome(item) for item in items]

    def one(index: int) -> None:
        outcome = outcomes[index]
        text = outcome.item.text
        if outcome.item.image:
            seen = descriptions.get(index)
            if isinstance(seen, BaseException) or seen is None:
                outcome.error = seen or RuntimeError("the picture was not described")
                return
            outcome.description = seen
            text = seen.text
        try:
            outcome.result = _tagged(case, engine, lambda: ask(client, case, text))()
        except Exception as error:  # noqa: BLE001 - reported on the item
            outcome.error = error
            return
        outcome.usd = call_cost(client, outcome.result)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        list(pool.map(call_tags.propagate(one), range(len(items))))
    return outcomes


def run_case(
    case: Case,
    items: list[Item],
    engine: str,
    model: str,
    *,
    descriptions: dict[int, Description | BaseException] | None = None,
) -> CaseRun:
    """Classify ``items`` with one engine. A client that cannot be built raises."""
    started = time.monotonic()
    client = build_classifier(engine, model)
    run = CaseRun(case, engine, getattr(client, "model_name", "") or model)
    if not supports(client, case.kind):
        run.skipped = f"answers {' and '.join(_kinds(client))} questions only"
        return run
    if descriptions is None:
        descriptions = describe_all(case, items)
    run.outcomes = _classify_items(client, case, engine, items, descriptions)
    run.seconds = time.monotonic() - started
    return run


# Question kinds as a sentence names them.
_KIND_NOUNS: dict[str, str] = {"choice": "pick-one", "predicate": "yes/no", "score": "scale"}


def _kinds(client: Any) -> list[str]:
    return [noun for kind, noun in _KIND_NOUNS.items() if supports(client, kind)]


def compare_case(
    case: Case, items: list[Item], selected_engine: str, selected_model: str
) -> list[CaseRun]:
    """Run the case on every Compare engine with credentials.

    Pictures are described once and shared, so the engines differ only in the
    classification. The selected engine keeps its selected model; the others
    use their catalog default.
    """
    descriptions = describe_all(case, items)
    runs: list[CaseRun] = []
    to_run: list[CaseRun] = []
    for selector in COMPARE_ENGINES:
        model = selected_model if selector == selected_engine else default_model(selector)
        run = CaseRun(case, selector, model)
        reason = engine_unready(selector)
        if reason:
            run.skipped = reason
        else:
            to_run.append(run)
        runs.append(run)

    def one(run: CaseRun) -> None:
        try:
            done = run_case(case, items, run.engine, run.model, descriptions=descriptions)
        except Exception as error:  # noqa: BLE001 - one engine failing skips it
            run.skipped = short_error(error)
            return
        run.model, run.outcomes, run.skipped, run.seconds = (
            done.model,
            done.outcomes,
            done.skipped,
            done.seconds,
        )

    with ThreadPoolExecutor(max_workers=len(to_run) or 1) as pool:
        list(pool.map(call_tags.propagate(one), to_run))
    return runs


# ── rendering ───────────────────────────────────────────────────────

BAR_WIDTH = 20
_EIGHTHS = " ▏▎▍▌▋▊▉"


def bar(fraction: float, width: int = BAR_WIDTH) -> str:
    """A horizontal bar ``width`` cells wide, filled to ``fraction``."""
    fraction = min(max(fraction, 0.0), 1.0)
    eighths = round(fraction * width * 8)
    full, part = divmod(eighths, 8)
    text = "█" * full + (_EIGHTHS[part] if part else "")
    return text.ljust(width)


def scale(position: float, width: int = BAR_WIDTH) -> str:
    """A track with a marker at ``position`` in [0, 1]."""
    index = round(min(max(position, 0.0), 1.0) * (width - 1))
    return "─" * index + "●" + "─" * (width - 1 - index)


def money(usd: Decimal | None) -> str:
    if usd is None:
        return "unpriced"
    value = float(usd)
    return f"${value:.6f}" if value < 0.01 else f"${value:.4f}"


def short_error(error: BaseException, length: int = 90) -> str:
    """The error's type, status code, and the start of its first line."""
    status = getattr(error, "status_code", None)
    # The library's classification of the failure, such as quota_exhausted.
    reason = getattr(getattr(error, "fallback_reason", None), "value", None)
    first = str(error).strip().splitlines()[0] if str(error).strip() else ""
    detail = f"{type(error).__name__}" + (f" {status}" if status else "")
    if reason:
        detail += f" {reason}"
    if first:
        detail += f": {clip(first, length)}"
    return detail


def clip(text: str, length: int = 72) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[: length - 1] + "…"


def native(result: Any) -> bool:
    """True when the engine reported probabilities rather than a hard answer."""
    return result.confidence is not None or result.probabilities is not None


def answer(case: Case, result: Any) -> str:
    """One short answer: the option, yes/no, or the level."""
    if result.refused:
        return "refused"
    if case.kind == "predicate":
        probability = result.probability or 0.0
        return "yes" if probability >= 0.5 else "no"
    return str(result.choice)


def _answer_detail(case: Case, result: Any) -> str:
    """The answer with its number, for a Compare row."""
    if result.refused:
        return "refused"
    if case.kind == "predicate":
        probability = result.probability or 0.0
        if not native(result):
            return f"{answer(case, result)} (hard)"
        return f"{answer(case, result)} {probability:.0%}"
    if case.kind == "score":
        return f"{result.choice} · {result.score:.2f}"
    confidence = result.confidence
    if confidence is None and result.probabilities:
        confidence = result.probabilities.get(str(result.choice))
    return f"{result.choice} {confidence:.0%}" if confidence is not None else f"{result.choice}"


def _item_heading(outcome: ItemOutcome) -> str:
    item = outcome.item
    if item.image:
        head = f"[b]{escape(item.label)}[/b]  [dim]{escape(item.image)}[/dim]"
        if outcome.description is not None:
            head += f"\n   [dim]seen: {escape(clip(outcome.description.text, 240))}[/dim]"
        return head
    return f"[b]{escape(item.label)}[/b]  [dim]{escape(clip(item.text))}[/dim]"


def _item_answer(case: Case, result: Any) -> list[str]:
    if result.refused:
        return ["   [yellow]refused to answer[/yellow]"]
    if case.kind == "choice":
        if result.probabilities:
            ranked = sorted(result.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
            width = max(len(value) for value, _ in ranked)
            lines = []
            for value, probability in ranked:
                name = escape(value.ljust(width))
                if value == result.choice:
                    name = f"[b]{name}[/b]"
                lines.append(f"   {name}  {bar(probability)} {probability:>4.0%}")
            return lines
        return [f"   → [b]{escape(str(result.choice))}[/b]  [dim](hard answer)[/dim]"]
    if case.kind == "predicate":
        probability = result.probability or 0.0
        note = "" if native(result) else "  [dim](hard answer)[/dim]"
        return [
            f"   [b]{answer(case, result):<3}[/b]  {bar(probability)} {probability:>4.0%}{note}"
        ]
    low, high = case.options[0].value, case.options[-1].value
    score = result.score or 0.0
    return [
        f"   {escape(low)} {scale(score)} {escape(high)}   "
        f"[b]{escape(str(result.choice))}[/b] [dim]({score:.2f})[/dim]"
    ]


def _meta(outcome: ItemOutcome) -> str:
    result = outcome.result
    usage = result.usage
    tokens = (usage.input_tokens or 0) + (usage.output_tokens or 0)
    parts = [f"{tokens} tok", f"{result.latency_ms:.0f} ms", money(outcome.usd)]
    if result.cache_hit:
        parts.append("cache hit")
    return f"   [dim]{' · '.join(parts)}[/dim]"


def _sum(values: list[Decimal | None]) -> Decimal | None:
    priced = [value for value in values if value is not None]
    return sum(priced, Decimal(0)) if priced else None


def _description_total(outcomes: list[ItemOutcome]) -> str:
    descriptions = [o.description for o in outcomes if o.description is not None]
    if not descriptions:
        return ""
    who = state.current_engine("completions") or "completions"
    model = state.current_model("completions")
    who = f"{who} {model}".strip()
    return f" · describing pictures ({escape(who)}) {money(_sum([d.usd for d in descriptions]))}"


def render_run(run: CaseRun) -> str:
    """Rich markup for one engine's run over the case's items."""
    case = run.case
    lines = [
        f"[b]{escape(case.question)}[/b]",
        f"[dim]{KIND_LABELS[case.kind]} · {escape(run.engine)} · {escape(run.model)}[/dim]",
        "",
    ]
    if run.skipped:
        lines.append(f"[yellow]{escape(run.engine)} {escape(run.skipped)}.[/yellow]")
        return "\n".join(lines)
    for outcome in run.outcomes:
        lines.append(_item_heading(outcome))
        if outcome.error is not None:
            lines.append(f"   [red]{escape(short_error(outcome.error))}[/red]")
        else:
            lines.extend(_item_answer(case, outcome.result))
            lines.append(_meta(outcome))
        lines.append("")
    answered = [o for o in run.outcomes if o.result is not None]
    tokens = sum(o.result.usage.input_tokens or 0 for o in answered)
    total = money(_sum([o.usd for o in answered]))
    lines.append(
        f"[dim]{len(answered)}/{len(run.outcomes)} answered · {tokens} input tokens · "
        f"classifier {total}{_description_total(run.outcomes)} · {run.seconds:.1f} s[/dim]"
    )
    if answered and not any(native(o.result) for o in answered):
        lines.append(
            "[dim]Structured-output engines give a hard answer. The Decisions engines "
            "and Jev report probabilities.[/dim]"
        )
    return "\n".join(lines)


def render_compare(case: Case, runs: list[CaseRun]) -> str:
    """Rich markup for the same case on several engines, one block per item."""
    lines = [
        f"[b]{escape(case.question)}[/b]",
        f"[dim]{KIND_LABELS[case.kind]} · compared across engines[/dim]",
        "",
    ]
    # An engine that failed every item (no credits, say) gets one line at the
    # end rather than the same error on every row.
    failed = [
        run
        for run in runs
        if not run.skipped and run.outcomes and all(o.error for o in run.outcomes)
    ]
    ran = [run for run in runs if not run.skipped and run not in failed]
    skipped = [run for run in runs if run.skipped]
    if not ran:
        lines.append("[yellow]No engine could run this case.[/yellow]")
    width = max((len(run.engine) for run in ran), default=0)
    items = ran[0].outcomes if ran else []
    details = [
        _answer_detail(case, o.result) for run in ran for o in run.outcomes if o.error is None
    ]
    column = max((len(detail) for detail in details), default=0)
    agree = 0
    for index, first in enumerate(items):
        lines.append(_item_heading(first))
        answers: set[str] = set()
        for run in ran:
            outcome = run.outcomes[index]
            name = escape(run.engine.ljust(width))
            if outcome.error is not None:
                lines.append(f"   {name}  [red]{escape(short_error(outcome.error, 50))}[/red]")
                continue
            result = outcome.result
            answers.add(answer(case, result))
            detail = escape(_answer_detail(case, result).ljust(column))
            lines.append(
                f"   {name}  [b]{detail}[/b]  [dim]{result.latency_ms:>6.0f} ms  "
                f"{money(outcome.usd)}[/dim]"
            )
        if len(answers) == 1:
            agree += 1
        lines.append("")
    if items and len(ran) > 1:
        lines.append(f"Engines agree on {agree} of {len(items)} items.")
    for run in ran:
        total = _sum([o.usd for o in run.outcomes])
        lines.append(
            f"[dim]{escape(run.engine)} ({escape(run.model)}): {money(total)}, "
            f"{run.seconds:.1f} s[/dim]"
        )
    if failed or skipped:
        lines.append("")
    for run in failed:
        error = run.outcomes[0].error
        lines.append(f"[red]{escape(run.engine)} failed: {escape(short_error(error, 70))}[/red]")
    if skipped:
        lines.append(
            "[dim]skipped: "
            + "; ".join(f"{escape(run.engine)} ({escape(run.skipped)})" for run in skipped)
            + "[/dim]"
        )
    return "\n".join(lines)
