"""Base class for capability screens.

Layout, top to bottom: title, subtitle, the engine bar (a screen that calls a
capability), the screen's controls, a response region that fills the remaining
height and scrolls, and a collapsible observability pane. A subclass sets
``capability`` and fills in ``compose_body`` with its controls only.

Before a call, a screen checks ``require_text`` for its input and
``require_ready`` for the engine; each explains in the result pane what is
missing. ``run_blocking``, ``run_awaitable``, and ``run_streaming`` run the
call off the UI and report a failure through ``report_error``.

Every worker a screen starts runs with the customer and project picked in the
sidebar as caller tags (``call_tags.bind``), so each library call is tagged
without the screens doing anything.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from rich.errors import MarkupError
from rich.markup import escape
from rich.text import Text
from textual.css.query import NoMatches
from textual.widgets import Collapsible, Label, Static
from textual.worker import WorkerFailed

from ... import call_tags, catalog, errors, readiness, state
from ..widgets import EngineBar, ObservabilityLog

#: What a runner does with its result when the caller names no handler.
ShowResult = Callable[[Any], None]


class CapabilityScreen(Vertical):
    """A content panel for one capability. Mounted inside the app's #content."""

    #: Human-readable title shown at the top of the screen.
    title_text: str = ""
    #: Optional one-line subtitle.
    subtitle_text: str = ""
    #: The capability this screen calls (a ``catalog.CAPABILITIES`` key). A
    #: screen that sets it gets an engine bar; one that leaves it empty does not.
    capability: str = ""
    #: Whether the engine bar offers the engine's models.
    pick_model: bool = True
    #: Plain text of the most recent result, kept so the user can copy it
    #: (errors included) with the app's "y" binding.
    _last_result: str = ""

    def compose(self) -> ComposeResult:
        yield Label(self.title_text, classes="screen-title")
        if self.subtitle_text:
            yield Label(self.subtitle_text, classes="screen-subtitle", id="subtitle")
        if self.capability:
            yield EngineBar(self.capability, models=self.pick_model)
        # Controls sit at natural height directly under the header.
        yield from self.compose_body()
        # The response fills the remaining height and scrolls on its own.
        with VerticalScroll(id="result-scroll"):
            yield Static("", id="result")
        # Observability starts collapsed so the response gets the space; toggle
        # with the "o" key binding or by clicking the header.
        with Collapsible(title="Observability events", collapsed=True, id="obs-panel"):
            yield ObservabilityLog()

    def compose_body(self) -> ComposeResult:
        """Override to supply the screen's inputs and action buttons only.

        The base provides the ``#result`` region below the controls, so
        subclasses must not yield their own result widget.
        """
        yield Static("")

    # ── before a call ────────────────────────────────────────────────

    def require_text(self, text: str, what: str) -> str | None:
        """``text`` stripped, or None after asking the user to enter ``what``."""
        text = text.strip()
        if not text:
            self.set_result("result", f"[yellow]Enter {escape(what)} first.[/yellow]")
            return None
        return text

    def selected_engine(self, capability: str = "") -> str:
        """The engine selected for ``capability`` (this screen's by default).

        With none selected, it selects ``readiness.default_engine`` and says so.
        """
        key = capability or self.capability
        selector = state.current_engine(key)
        if not selector:
            selector = readiness.default_engine(key)
            state.set_engine(key, selector)
            self.app.notify(f"{catalog.CAPABILITIES[key].label} engine set to {selector}.")
            self.refresh_engine_bar()
        return selector

    def require_ready(self, capability: str = "") -> bool:
        """True when ``capability`` (this screen's by default) can run here.

        A saved model the provider has retired is replaced with the engine's
        default. When the capability cannot run, the result pane says why.
        """
        key = capability or self.capability
        self.selected_engine(key)
        reason = readiness.unready_reason(key)
        if reason:
            self.set_result("result", f"[yellow]{escape(reason)}[/yellow]")
        else:
            healed = state.heal_retired_model(key)
            if healed is not None:
                old, new = healed
                self.app.notify(f"{old} is retired; switched to {new}.", severity="warning")
        self.refresh_engine_bar()
        return not reason

    # ── the engine bar ───────────────────────────────────────────────

    def refresh_engine_bar(self) -> None:
        for bar in self.query(EngineBar):
            bar.refresh_line()

    def on_engine_bar_changed(self, event: EngineBar.Changed) -> None:
        self.engine_changed()

    def engine_changed(self) -> None:
        """Called after the user picks another engine or model. Override to
        reset what depended on the old one."""

    # ── running a call ───────────────────────────────────────────────

    def run_worker(self, work: Any, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        """Textual's ``run_worker``, tagged with the customer and project picked now."""
        return super().run_worker(call_tags.bind(work), *args, **kwargs)

    def set_result(self, widget_id: str, text: str) -> None:
        """Show ``text`` (Rich markup) in a result widget.

        Text that is not valid markup, such as a provider answer holding
        ``[/]``, is shown as it is. A screen the user has left shows nothing.
        """
        if not self.is_mounted:
            return
        try:
            content = Text.from_markup(text)
        except MarkupError:
            content = Text(text)
        try:
            self.query_one(f"#{widget_id}", Static).update(content)
        except NoMatches:
            return
        if widget_id == "result":
            # Plain text for the app's "y" (copy result) binding.
            self._last_result = content.plain

    def report_error(
        self, error: BaseException, *, action: str, result_id: str = "result"
    ) -> errors.CallError:
        """Log a failed call and show it in the result pane."""
        described = errors.report(error, action=action)
        self.set_result(result_id, described.markup())
        return described

    def _deliver(
        self, value: Any, on_success: ShowResult | None, *, action: str, result_id: str
    ) -> None:
        """Hand a finished call's value to ``on_success``, or show it as text.

        A failure while rendering is reported like a failed call, so the pane
        never stays on its "Working…" line.
        """
        if not self.is_mounted:
            return
        try:
            if on_success is None:
                self.set_result(result_id, str(value))
            else:
                on_success(value)
        except Exception as error:  # noqa: BLE001 - the error boundary for rendering
            self.report_error(error, action=f"Showing the result of {action}", result_id=result_id)

    def run_blocking(
        self,
        call: Callable[[], Any],
        *,
        on_success: ShowResult | None = None,
        description: str = "Working",
        result_id: str = "result",
    ) -> None:
        """Run a blocking library call in a thread worker, then report back.

        A thread worker keeps the UI responsive while the call blocks. The
        value goes to ``on_success``, or is shown as text when there is none;
        a failure goes through ``report_error``.
        """
        self.set_result(result_id, f"[dim]{description}…[/dim]")
        # Read the tags now, when the user started the action.
        tagged_call = call_tags.bind(call)

        async def runner() -> None:
            # exit_on_error=False: a failed provider call is reported in the UI,
            # not fatal to the app (Textual's default would tear the app down).
            worker_obj = self.app.run_worker(
                tagged_call, thread=True, exclusive=False, exit_on_error=False
            )
            try:
                value = await worker_obj.wait()
            except WorkerFailed as failed:
                self.report_error(failed.error, action=description, result_id=result_id)
                return
            self._deliver(value, on_success, action=description, result_id=result_id)

        self.run_worker(runner(), exclusive=False, exit_on_error=False)

    def run_awaitable(
        self,
        make_coro: Callable[[], Awaitable[Any]],
        *,
        on_success: ShowResult | None = None,
        description: str = "Working",
        result_id: str = "result",
    ) -> None:
        """Await an async library call (``asend_*``) on Textual's event loop.

        The async calls yield the loop during network I/O, so no thread is
        needed. ``make_coro`` is called inside the worker, so the coroutine is
        created on the loop that awaits it.
        """
        self.set_result(result_id, f"[dim]{description}…[/dim]")

        async def runner() -> None:
            try:
                value = await make_coro()
            except Exception as error:  # noqa: BLE001 - the error boundary for the call
                self.report_error(error, action=description, result_id=result_id)
                return
            self._deliver(value, on_success, action=description, result_id=result_id)

        self.run_worker(runner(), exclusive=False, exit_on_error=False)

    def run_streaming(
        self,
        open_stream: Callable[[], Any],
        *,
        prefix: str = "",
        description: str = "Streaming",
        result_id: str = "result",
    ) -> None:
        """Consume a provider text-chunk stream, rendering it live in the result pane.

        ``open_stream`` runs on a worker thread and returns an iterator of text
        chunks (e.g. ``client.send_prompt_streaming(prompt)``). Each chunk is
        appended and the pane is updated from the app thread; a provider or
        configuration error is shown in the pane instead of crashing the app.
        """
        self.set_result(result_id, f"{escape(prefix)}[dim]{description}…[/dim]")

        def worker() -> None:
            parts: list[str] = []
            try:
                for chunk in open_stream():
                    parts.append(str(chunk))
                    self.app.call_from_thread(
                        self._render_stream, result_id, prefix, "".join(parts), len(parts), False
                    )
            except Exception as error:  # noqa: BLE001 - the error boundary for the stream
                self.app.call_from_thread(
                    self.report_error, error, action=description, result_id=result_id
                )
                return
            self.app.call_from_thread(
                self._render_stream, result_id, prefix, "".join(parts), len(parts), True
            )

        self.run_worker(worker, thread=True, exclusive=False, exit_on_error=False)

    def _render_stream(
        self, result_id: str, prefix: str, text: str, chunk_count: int, done: bool
    ) -> None:
        if not self.is_mounted:
            return
        # Escape the prompt echo and provider chunks so bracketed content
        # (code, chat tokens like [/INST]) renders literally instead of being
        # parsed as Rich markup (which would raise and abort the stream). Only
        # the app's own decorations below are real markup.
        safe = f"{escape(prefix)}{escape(text)}"
        if done:
            body = f"{safe}\n\n[dim]— streamed {chunk_count} chunks[/dim]"
        else:
            body = f"{safe} [dim]▌[/dim]"  # cursor while streaming
        self.set_result(result_id, body)

    def reveal_obs_panel(self) -> None:
        """Expand this screen's observability pane and scroll it into view.

        The screen is a scrolling column, so a freshly expanded pane can sit
        below the fold under tall controls. Expanding a Collapsible schedules a
        deferred re-layout, so the scroll is queued with ``call_after_refresh``
        to run against the pane's expanded height rather than its collapsed one.
        """
        try:
            panel = self.query_one("#obs-panel", Collapsible)
        except NoMatches:
            return
        panel.collapsed = False
        self.call_after_refresh(panel.scroll_visible, animate=False)

    def generate_prompt(self, kind: str, fill: Callable[[str], None]) -> None:
        """Generate a fresh prompt of ``kind`` via the completions API.

        Generation uses the completions engine regardless of this screen's own
        capability, so it gates on completions readiness and passes the result
        to ``fill``. The call runs under a ``prompt-generation`` observability
        context (reset afterwards so it does not leak onto later calls sharing
        the worker thread), and on success reveals the observability pane when
        observability is enabled so the events the call emitted are visible.
        """
        if not self.require_ready("completions"):
            return
        from ... import promptgen

        def call() -> str:
            from ai_api_unified.middleware import reset_observability_context

            token = call_tags.set_context(
                caller_id="sample-app", session_id="tui", workflow_id="prompt-generation"
            )
            try:
                return promptgen.generate_prompt(kind)
            finally:
                # Reset so the worker thread does not carry this context onto the
                # next call that reuses the thread (it would mislabel that call).
                reset_observability_context(token)

        def on_success(text: str) -> None:
            fill(text)
            # Only reveal the pane when observability is on; otherwise the call
            # emits no events and the pane would expand onto stale/empty content.
            from ... import middleware_profile as mp

            if mp.read_profile().observability.enabled:
                self.reveal_obs_panel()

        self.run_blocking(
            call,
            on_success=on_success,
            description="Generating a prompt via completions",
        )
