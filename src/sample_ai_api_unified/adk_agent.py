"""A Google ADK agent whose model calls go through ai-api-unified.

``UnifiedLlm`` (``ai_api_unified.adk``, from the library's ``adk`` extra) is
an ADK model class. An ``LlmAgent`` built on it sends each model call through
a completions client built like ``AIFactory.get_ai_completions_client()``, so
the engine, model, and fallback chain come from ``.env``. A model named
``ai-api-unified/<engine>:<model>`` pins every call to one model, and
``provider_options`` go with every call.

``UnifiedLlm`` keeps nothing between calls. The ADK session holds the
conversation, with each turn's provider data, so the app sends every turn
(``run_turn``) through a new ``UnifiedLlm`` and ``Runner``, and the session
lives in SQLite. A turn sent after the app restarts continues the
conversation.

Each final model response carries ``custom_metadata["ai_api_unified"]``: the
engine and model that answered, the provider, a model pin or router tier, and
the cost. ``transcript`` renders a session's events with that line under
each response.

``run`` runs these coroutines from a worker thread on one event loop that
stays open: a provider SDK's async HTTP client closes its connections on the
loop that opened them, when it is collected, which fails on a closed loop.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Coroutine, TypeVar

from rich.markup import escape

from . import results

if TYPE_CHECKING:
    from google.adk.events import Event
    from google.adk.models import BaseLlm
    from google.adk.sessions import Session

T = TypeVar("T")

APP_NAME = "sample-ai-api-unified"
USER_ID = "sample-user"
AGENT_NAME = "weather_helper"
INSTRUCTION = (
    "You answer weather questions. Call get_weather for a city's weather; never guess. "
    "Keep answers to a sentence or two."
)
#: The key in a model response's custom_metadata that ai-api-unified fills.
METADATA_KEY = "ai_api_unified"

SAMPLE_MESSAGE = "What's the weather in Oslo, and do I need a coat?"
#: The demo's tool turn, then a follow-up only the stored history can answer.
DEMO_QUESTION = "What is the weather in Lisbon?"
DEMO_FOLLOW_UP = (
    "Which city did I ask about, and what temperature did the tool report? "
    "Answer in one short sentence."
)

# A tiny, deterministic weather "backend" for the agent's tool.
_WEATHER: dict[str, tuple[int, str]] = {
    "lisbon": (17, "sunny"),
    "oslo": (-3, "snow"),
    "tokyo": (12, "cloudy"),
    "nairobi": (24, "clear"),
}


def get_weather(city: str) -> dict[str, Any]:
    """Get the current temperature in Celsius and the sky for a city."""
    name = city.strip().title()
    # A city with no entry gets a temperature that is the same on every run.
    temp_c, sky = _WEATHER.get(name.lower(), (sum(map(ord, name)) % 30, "clear"))
    return {"city": name, "temp_c": temp_c, "sky": sky}


@dataclass(frozen=True)
class AgentOptions:
    """How the agent's ``UnifiedLlm`` calls the library."""

    #: ``<engine>:<model>`` to pin every call to, or "" for the client's own
    #: model and routing.
    pin: str = ""
    #: Turn off the provider SDK's retries, so each call gets one attempt.
    one_attempt: bool = False


def make_llm(options: AgentOptions) -> BaseLlm:
    """A new ``UnifiedLlm``. It builds its completions client on first use."""
    from ai_api_unified import RETRY_POLICY_NONE, AIBaseCompletions
    from ai_api_unified.adk import MODEL_NAME, UnifiedLlm

    kwargs: dict[str, Any] = {}
    if options.pin:
        kwargs["model"] = f"{MODEL_NAME}/{options.pin}"
    if options.one_attempt:
        kwargs["provider_options"] = {
            AIBaseCompletions.PROVIDER_OPTION_RETRY_POLICY: RETRY_POLICY_NONE
        }
    return UnifiedLlm(**kwargs)


# ── the event loop ───────────────────────────────────────────────────

_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def run(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` on the agent's event loop, in this thread's context, and
    wait for it. Call it from a worker thread.

    The context carries the caller tags the worker runs with
    (``call_tags.bind``) to the library calls ``coro`` makes.
    """
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="adk-agent", daemon=True).start()
        loop = _loop
    context = contextvars.copy_context()

    async def in_context() -> T:
        return await loop.create_task(coro, context=context)

    return asyncio.run_coroutine_threadsafe(in_context(), loop).result()


# ── the session store ────────────────────────────────────────────────


def _store(db_path: Path) -> Any:
    from google.adk.sessions.sqlite_session_service import SqliteSessionService

    return SqliteSessionService(db_path=str(db_path))


async def new_session(db_path: Path) -> Session:
    return await _store(db_path).create_session(app_name=APP_NAME, user_id=USER_ID)


async def latest_session(db_path: Path) -> Session | None:
    """The session updated last, with its events, or None when there is none."""
    store = _store(db_path)
    listed = await store.list_sessions(app_name=APP_NAME, user_id=USER_ID)
    if not listed.sessions:
        return None
    newest = max(listed.sessions, key=lambda session: session.last_update_time)
    return await store.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=newest.id)


# ── a turn ───────────────────────────────────────────────────────────


@dataclass
class Turn:
    """One turn as it runs: the events it has added, and the text of a model
    response that is still streaming."""

    message: str
    events: list[Event] = field(default_factory=list)
    thinking: str = ""
    text: str = ""

    def add(self, event: Event) -> None:
        """Take the next event. A partial event carries the next piece of the
        response; the whole response follows as one event that is not."""
        if not event.partial:
            self.events.append(event)
            self.thinking = self.text = ""
            return
        for part in _parts(event):
            if part.text and part.thought:
                self.thinking += part.text
            elif part.text:
                self.text += part.text


@dataclass(frozen=True)
class TurnResult:
    #: The session as the store holds it after the turn.
    session: Session
    turn: Turn
    stopped: bool


async def run_turn(
    llm: BaseLlm,
    turn: Turn,
    *,
    session_id: str,
    db_path: Path,
    stream: bool,
    stop: threading.Event | None = None,
    on_progress: Callable[[Turn], None] | None = None,
) -> TurnResult:
    """Send ``turn.message`` to an agent on ``llm`` through a new ``Runner``
    on the stored session.

    ``stream`` asks ADK for SSE streaming, which yields partial events as the
    model writes. ``on_progress`` sees ``turn`` after every event. When
    ``stop`` is set, the turn ends at its next event; the session keeps the
    message but not the partial answer.
    """
    from google.adk.agents import LlmAgent
    from google.adk.agents.run_config import RunConfig, StreamingMode
    from google.adk.runners import Runner
    from google.genai import types

    store = _store(db_path)
    agent = LlmAgent(name=AGENT_NAME, model=llm, instruction=INSTRUCTION, tools=[get_weather])
    runner = Runner(app_name=APP_NAME, agent=agent, session_service=store)
    events = runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text=turn.message)]),
        run_config=RunConfig(streaming_mode=StreamingMode.SSE if stream else StreamingMode.NONE),
    )
    stopped = False
    try:
        async for event in events:
            if stop is not None and stop.is_set():
                stopped = True
                break
            turn.add(event)
            if on_progress is not None:
                on_progress(turn)
    finally:
        await events.aclose()
    session = await store.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id)
    return TurnResult(session, turn, stopped)


# ── rendering ────────────────────────────────────────────────────────


def _parts(event: Event) -> list[Any]:
    return list(event.content.parts) if event.content and event.content.parts else []


def _metadata(event: Event) -> dict[str, Any]:
    return (event.custom_metadata or {}).get(METADATA_KEY) or {}


def cost(event: Event) -> Decimal | None:
    """What the library priced a model response at, or None."""
    value = _metadata(event).get("cost_usd")
    return None if value is None else Decimal(str(value))


def served(event: Event) -> str:
    """How the library served a model response, from its custom metadata and
    usage, or "" for an event the library did not answer."""
    meta = _metadata(event)
    if not meta:
        return ""
    engine = meta.get("provider_engine") or meta.get("provider") or "?"
    items = [f"{engine} · {meta.get('model_name') or '?'}"]
    provider = meta.get("provider")
    if provider and provider != engine:
        items[0] += f" ({provider})"
    if meta.get("model_pin"):
        items.append(f"pinned to {meta['model_pin']}")
    elif meta.get("route_tier"):
        items.append(f"router tier {meta['route_tier']} by {meta.get('route_method')}")
    usage = event.usage_metadata
    if usage is not None:
        items.append(
            f"{usage.prompt_token_count or 0:,} in / {usage.candidates_token_count or 0:,} out tokens"
        )
    items.append(results.usd(cost(event)))
    return " · ".join(items)


def _event_lines(event: Event) -> list[str]:
    lines = []
    for part in _parts(event):
        if part.function_call is not None:
            call = part.function_call
            args = json.dumps(dict(call.args or {}), default=str)
            lines.append(f"[cyan]→ tool call[/cyan] {escape(call.name or '')}({escape(args)})")
        elif part.function_response is not None:
            response = part.function_response
            output = results.call_text(response.response or {})
            lines.append(
                f"[green]← tool result[/green] {escape(response.name or '')} → {escape(output)}"
            )
        elif part.text and part.thought:
            lines.append(f"[dim]Thinking: {escape(part.text.strip())}[/dim]")
        elif part.text:
            label = "You" if event.author == "user" else "Agent"
            lines.append(f"[b]{label}:[/b] {escape(part.text.strip())}")
    if event.error_message:
        lines.append(
            f"[red]{escape(event.error_code or 'error')}: {escape(event.error_message)}[/red]"
        )
    line = served(event)
    if line:
        lines.append(f"[dim]{escape(line)}[/dim]")
    return lines


def transcript(events: list[Event]) -> str:
    """Rich markup for a session's events: messages, tool calls and results,
    and how the library served each model response."""
    return "\n\n".join(line for event in events for line in _event_lines(event))


def live(history: list[Event], turn: Turn, *, cursor: bool) -> str:
    """Rich markup for the session so far and a turn that is running."""
    blocks = [transcript(history)] if history else []
    blocks.append(f"[b]You:[/b] {escape(turn.message)}")
    blocks.extend(line for event in turn.events for line in _event_lines(event))
    if turn.thinking:
        blocks.append(f"[dim]Thinking: {escape(turn.thinking)}[/dim]")
    if turn.text or cursor:
        blocks.append(f"[b]Agent:[/b] {escape(turn.text)}" + (" [dim]▌[/dim]" if cursor else ""))
    return "\n\n".join(blocks)


def turn_summary(turn: Turn) -> str:
    """The model calls and tool calls a turn made, and what they cost, in
    plain text."""
    model_calls = [event for event in turn.events if _metadata(event)]
    tool_calls = sum(
        1 for event in turn.events for part in _parts(event) if part.function_call is not None
    )
    costs = [cost(event) for event in model_calls]
    priced = [amount for amount in costs if amount is not None]
    total = results.usd(sum(priced, Decimal(0)) if priced else None)
    unpriced = len(costs) - len(priced)
    if priced and unpriced:
        total += f" ({unpriced} unpriced)"
    calls = f"{len(model_calls)} model call{'' if len(model_calls) == 1 else 's'}"
    tools = f"{tool_calls} tool call{'' if tool_calls == 1 else 's'}"
    return f"This turn: {calls}, {tools}, {total}"
