"""A capability's engine and model, with buttons to change either.

Every capability screen shows one. The Engine… menu lists the capability's
engines with what each one lacks here; picking one whose provider has no
credentials then opens the key form. The Model… menu lists the engine's
models and "Custom model…" for any id the provider serves. After a change the
bar posts ``EngineBar.Changed`` so the screen can react.
"""

from __future__ import annotations

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Button, Static

from ... import catalog, readiness, state
from ..modals import ChoiceModal, OnboardingModal, TextModal

CUSTOM_MODEL = "\x00custom"


class EngineBar(Horizontal):
    class Changed(Message):
        """The engine or model changed."""

        def __init__(self, capability: str) -> None:
            super().__init__()
            self.capability = capability

    def __init__(self, capability: str, *, models: bool = True) -> None:
        super().__init__(classes="engine-bar")
        self.capability = capability
        self._models = models

    def compose(self) -> ComposeResult:
        yield Static("", classes="engine-line")
        yield Button("Engine…", id="engine")
        if self._models:
            yield Button("Model…", id="model")

    def on_mount(self) -> None:
        self.refresh_line()

    def refresh_line(self) -> None:
        """Show the engine, the model the next call will use, and any problem."""
        engine = state.current_engine(self.capability)
        model, _ = state.resolve_model(self.capability)
        text = f"engine: {escape(engine or 'none selected')}"
        if self._models:
            text += f" · model: {escape(model or 'engine default')}"
        reason = readiness.unready_reason(self.capability)
        if reason:
            text += f"\n[yellow]{escape(reason)}[/yellow]"
        self.query_one(".engine-line", Static).update(text)

    def _changed(self) -> None:
        self.refresh_line()
        self.post_message(self.Changed(self.capability))

    # ── engine ───────────────────────────────────────────────────────

    @on(Button.Pressed, "#engine")
    def _pick_engine(self, event: Button.Pressed) -> None:
        event.stop()
        current = state.current_engine(self.capability)
        options = []
        for engine in catalog.CAPABILITIES[self.capability].engines:
            reason = readiness.engine_unready(self.capability, engine.selector)
            label = engine.selector + (" (current)" if engine.selector == current else "")
            label += f" · {reason}" if reason else (f" · {engine.note}" if engine.note else "")
            options.append((label, engine.selector))
        title = f"{catalog.CAPABILITIES[self.capability].label} engine"
        self.app.push_screen(ChoiceModal(title, options), self._engine_chosen)

    def _engine_chosen(self, selector: str | None) -> None:
        if not selector:
            return
        if selector != state.current_engine(self.capability):
            state.set_engine(self.capability, selector)
            self._changed()
        provider = catalog.provider_for_engine(self.capability, selector)
        if provider is not None and catalog.missing_keys(provider):
            # Cancelling leaves the engine selected; the bar says what it lacks.
            self.app.push_screen(OnboardingModal(provider), lambda _ready: self.refresh_line())

    # ── model ────────────────────────────────────────────────────────

    @on(Button.Pressed, "#model")
    def _pick_model(self, event: Button.Pressed) -> None:
        event.stop()
        selector = state.current_engine(self.capability)
        engine = catalog.engine_for(self.capability, selector) if selector else None
        if engine is None:
            self.app.notify("Pick an engine first.", severity="warning")
            return
        current, _ = state.resolve_model(self.capability)
        options = [
            (f"{'● ' if model == current else '  '}{model}", model) for model in engine.models
        ]
        options.append(("  Custom model…", CUSTOM_MODEL))
        self.app.push_screen(ChoiceModal(f"{selector} model", options), self._model_chosen)

    def _model_chosen(self, model: str | None) -> None:
        if not model:
            return
        if model == CUSTOM_MODEL:
            current, _ = state.resolve_model(self.capability)
            self.app.push_screen(
                TextModal(
                    "Custom model",
                    message="Any model id the provider serves.",
                    value=current,
                ),
                self._model_chosen,
            )
            return
        state.set_model(self.capability, model)
        self._changed()
