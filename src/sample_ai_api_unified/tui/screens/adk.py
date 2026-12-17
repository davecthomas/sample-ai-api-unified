"""ADK agent screen: a Google ADK agent whose model calls go through ai-api-unified.

The agent is an ``LlmAgent`` on ``UnifiedLlm`` with one tool, ``get_weather``
(see ``adk_agent``). Every turn builds a new ``UnifiedLlm`` and ``Runner``
that read the ADK session from SQLite (``paths.ADK_SESSIONS_PATH``), so the
history, tool calls and results included, comes from the store and not from
this screen. The screen opens on the newest stored session, so a
conversation goes on after the app restarts. Under each answer, a line from
the response's ``custom_metadata`` names the engine, model, and cost.

Send runs a turn. Stream runs it with ADK's SSE streaming, showing the text
as the model writes it; a pinned model answers in one piece. Stop ends a
streamed turn at its next piece: the session keeps the message, not the
partial answer. Demo runs, in a new session, a tool turn and then a streamed
follow-up that only the stored history can answer.

The agent runs on its own event loop (``adk_agent.run``), waited on from a
worker thread: building a completions client blocks the loop it runs on.
"""

from __future__ import annotations

import threading
from functools import partial
from typing import Any

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Input, Label, Switch

from ... import adk_agent, paths, state
from .base import CONVERSATION_PII_REASON, STOPPED_COST_NOTE, CapabilityScreen

# UnifiedLlm sends each model call with send_conversation on a completions client.
CAPABILITY = "completions"

#: The message and whether to stream it, for each turn one press runs.
Steps = list[tuple[str, bool]]

EVERY_TURN_NOTE = (
    "Each turn runs on a new UnifiedLlm and Runner, which read the history from the session."
)
DEMO_NOTE = (
    "Demo: the follow-up ran on a second Runner and UnifiedLlm. It could name the "
    "city and the temperature only from the tool result stored in the session."
)
PINNED_STREAM_NOTE = "A pinned model answers in one piece, even when streamed."
STOPPED_NOTE = "— stopped; the session keeps your message but not the partial answer"


class AdkScreen(CapabilityScreen):
    title_text = "Google ADK agent (UnifiedLlm)"
    subtitle_text = (
        "An ADK LlmAgent whose model calls go through the completions engine below. "
        "Its session lives in SQLite."
    )
    capability = CAPABILITY

    def __init__(self) -> None:
        super().__init__()
        #: The session the next turn continues; None starts a new one.
        self._session_id: str | None = None
        #: The session's events as the store held them after the last turn.
        self._history: list[Any] = []
        # One turn at a time: turns add to the same session.
        self._busy = False

    def compose_body(self) -> ComposeResult:
        yield Input(placeholder="Ask the agent about the weather in a city…", id="message")
        with Horizontal(classes="form-row"):
            yield Label("pin the selected model")
            yield Switch(value=False, id="pin")
            yield Label("one attempt (no SDK retries)")
            yield Switch(value=False, id="one-attempt")
        with Horizontal(classes="actions"):
            yield Button("Send", variant="primary", id="send")
            yield Button("Stream", id="stream")
            yield self.stop_button()
            yield Button("Demo", id="demo")
            yield Button("Sample", id="sample")
            yield Button("New session", id="new")

    def on_mount(self) -> None:
        self._busy = True
        self.set_result("result", "[dim]Opening the newest stored session…[/dim]")
        self.run_worker(self._open_latest, thread=True, exclusive=False, exit_on_error=False)

    # ── the session ──────────────────────────────────────────────────

    def _session_line(self, note: str) -> str:
        where = paths.ADK_SESSIONS_PATH.name
        if self._session_id is None:
            return f"[dim]{escape(note)}[/dim]"
        count = len(self._history)
        events = f"{count} event{'' if count == 1 else 's'}"
        text = f"Session {self._session_id[:8]} · {events} in {where}. {note}"
        return f"[dim]{escape(text)}[/dim]"

    def _open_latest(self) -> None:
        """Worker: show the newest stored session, which an earlier run of
        the app may have left."""
        try:
            session = adk_agent.run(adk_agent.latest_session(paths.ADK_SESSIONS_PATH))
        except Exception as error:  # noqa: BLE001 - the error boundary for the store
            self.app.call_from_thread(
                self.report_error, error, action="Opening the ADK session store"
            )
        else:
            self.app.call_from_thread(self._opened, session)
        finally:
            self.app.call_from_thread(self._idle)

    def _opened(self, session: Any) -> None:
        if session is None:
            self._show_empty()
            return
        self._session_id = session.id
        self._history = list(session.events)
        body = adk_agent.transcript(self._history)
        note = self._session_line("Resumed: the newest session in the store.")
        self.set_result("result", f"{body}\n\n{note}" if body else note)

    def _show_empty(self) -> None:
        where = paths.ADK_SESSIONS_PATH.name
        self.set_result(
            "result",
            "[dim]The agent answers weather questions with a get_weather tool. Send a "
            f"message, or press Demo. The next turn starts a session in {escape(where)}.\n"
            f"{escape(EVERY_TURN_NOTE)}[/dim]",
        )

    @on(Button.Pressed, "#new")
    def _on_new(self) -> None:
        if self._is_busy():
            return
        self._session_id = None
        self._history = []
        self._show_empty()

    @on(Button.Pressed, "#sample")
    def _on_sample(self) -> None:
        self.query_one("#message", Input).value = adk_agent.SAMPLE_MESSAGE

    # ── running turns ────────────────────────────────────────────────

    @on(Button.Pressed, "#send")
    def _on_send(self) -> None:
        self._send(stream=False)

    @on(Input.Submitted, "#message")
    def _on_submit(self) -> None:
        self._send(stream=False)

    @on(Button.Pressed, "#stream")
    def _on_stream(self) -> None:
        self._send(stream=True)

    @on(Button.Pressed, "#demo")
    def _on_demo(self) -> None:
        steps = [(adk_agent.DEMO_QUESTION, False), (adk_agent.DEMO_FOLLOW_UP, True)]
        self._start(steps, new_session=True, note=DEMO_NOTE)

    def _send(self, *, stream: bool) -> None:
        message = self.require_text(self.query_one("#message", Input).value, "a message")
        if message is not None:
            self._start([(message, stream)], new_session=False, typed=True)

    def _is_busy(self) -> bool:
        if self._busy:
            self.app.notify("The agent is busy; wait for it to finish.", severity="warning")
        return self._busy

    def _idle(self) -> None:
        self._busy = False
        self.end_stoppable()

    def _options(self) -> adk_agent.AgentOptions:
        """The agent options the switches set. Call after ``require_ready``,
        which replaces a retired model."""
        pin = ""
        if self.query_one("#pin", Switch).value:
            model, _ = state.resolve_model(CAPABILITY)
            if model:
                pin = f"{state.current_engine(CAPABILITY)}:{model}"
        return adk_agent.AgentOptions(
            pin=pin, one_attempt=self.query_one("#one-attempt", Switch).value
        )

    def _start(
        self, steps: Steps, *, new_session: bool, note: str = "", typed: bool = False
    ) -> None:
        """Run ``steps`` in order, on a new session or the current one.
        ``typed`` clears the message box once its turn is stored."""
        if self._is_busy():
            return
        if not self.require_ready():
            return
        if not self.require_pii_off("An ADK agent turn", CONVERSATION_PII_REASON):
            return
        options = self._options()
        self._busy = True
        session_id = None if new_session else self._session_id
        history = [] if new_session else list(self._history)
        stop = self.start_stoppable() if any(stream for _, stream in steps) else None
        first = adk_agent.Turn(steps[0][0])
        self.set_result("result", adk_agent.live(history, first, cursor=True))
        work = partial(self._run_steps, steps, session_id, history, options, stop, note, typed)
        self.run_worker(work, thread=True, exclusive=False, exit_on_error=False)

    def _run_steps(
        self,
        steps: Steps,
        session_id: str | None,
        history: list[Any],
        options: adk_agent.AgentOptions,
        stop: threading.Event | None,
        note: str,
        typed: bool,
    ) -> None:
        """Worker: run each turn on a new ``UnifiedLlm``, then show the
        session as the store holds it."""
        store = paths.ADK_SESSIONS_PATH
        turn: adk_agent.Turn | None = None
        try:
            if session_id is None:
                session_id = adk_agent.run(adk_agent.new_session(store)).id
            for number, (message, stream) in enumerate(steps, start=1):
                turn = adk_agent.Turn(message)
                shown = list(history)

                def progress(running: adk_agent.Turn, shown: list[Any] = shown) -> None:
                    body = adk_agent.live(shown, running, cursor=True)
                    self.app.call_from_thread(self.set_result, "result", body)

                result = adk_agent.run(
                    adk_agent.run_turn(
                        adk_agent.make_llm(options),
                        turn,
                        session_id=session_id,
                        db_path=store,
                        stream=stream,
                        stop=stop,
                        on_progress=progress,
                    )
                )
                history = list(result.session.events)
                last = number == len(steps) or result.stopped
                notes = [note] if last and note and not result.stopped else []
                if stream and options.pin:
                    notes.append(PINNED_STREAM_NOTE)
                self.app.call_from_thread(
                    self._turn_done, result, shown, notes, typed and not result.stopped
                )
                if result.stopped:
                    break
        except Exception as error:  # noqa: BLE001 - the error boundary for the agent
            above = adk_agent.live(history, turn, cursor=False) if turn else ""
            self.app.call_from_thread(self._turn_failed, error, session_id, above)
        finally:
            self.app.call_from_thread(self._idle)

    def _turn_done(
        self, result: adk_agent.TurnResult, before: list[Any], notes: list[str], clear: bool
    ) -> None:
        self._session_id = result.session.id
        self._history = list(result.session.events)
        if clear:
            self.query_one("#message", Input).value = ""
        if result.stopped:
            # The stopped response never arrived whole, so no event says
            # what it cost; the library's cost event estimates it.
            body = adk_agent.live(before, result.turn, cursor=False)
            summary = [STOPPED_NOTE, STOPPED_COST_NOTE]
        else:
            body = adk_agent.transcript(self._history)
            summary = [adk_agent.turn_summary(result.turn)]
        lines = [f"[dim]{escape(text)}[/dim]" for text in summary + notes]
        lines.append(self._session_line(EVERY_TURN_NOTE))
        self.set_result("result", body + "\n\n" + "\n".join(lines))

    def _turn_failed(self, error: BaseException, session_id: str | None, above: str) -> None:
        # The session keeps the message, so the next turn goes on from it.
        self._session_id = session_id
        self.report_error(error, action="The ADK agent turn", above=above)
