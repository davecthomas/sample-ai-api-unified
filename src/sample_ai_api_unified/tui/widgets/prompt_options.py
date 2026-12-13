"""The per-call options panel: system prompt, limits, thinking, caches, a
model pin, and attached images. With ``turn=True``, for conversation and
structured calls, it adds temperature and a switch that skips the fallback
chain. With ``builtin_tools=True`` it adds the built-in tools picker, which
checks the model's tools when the panel opens.

It starts collapsed, and its title lists the options in use. A screen reads
them with ``options()``, which raises ValueError with a message for the user
when a value does not parse or a built-in tool lacks a required setting.
"""

from __future__ import annotations

from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Collapsible, Input, Label, Select, Static, Switch

from ... import samples
from ...prompt_options import (
    PROMPT_CACHE_RETENTIONS,
    RESPONSE_CACHE_MODES,
    THINKING_LEVELS,
    PromptOptions,
    parse_positive,
    parse_temperature,
)
from ..modals import ChoiceModal, TextModal
from .builtin_tools import BuiltinToolsPicker

OTHER_FILE = "\x00other"


def _select(choices: tuple[str, ...], blank: str, widget_id: str) -> Select:
    return Select([(choice, choice) for choice in choices], prompt=blank, id=widget_id)


def _chosen(select: Select) -> str:
    return select.value if isinstance(select.value, str) else ""


class PromptOptionsPanel(Vertical):
    def __init__(self, *, turn: bool = False, builtin_tools: bool = False) -> None:
        super().__init__(classes="prompt-options")
        self._turn = turn
        self._builtin_tools = builtin_tools
        self._images: list[Path] = []

    def compose(self) -> ComposeResult:
        with Collapsible(title="Options", collapsed=True):
            yield Input(placeholder="System prompt (optional)", id="opt-system")
            with Horizontal(classes="form-row"):
                yield Label("max tokens")
                yield Input(type="integer", id="opt-max-tokens", classes="number")
                yield Label("timeout (s)")
                yield Input(type="number", id="opt-timeout", classes="number")
                yield Label("thinking")
                yield _select(THINKING_LEVELS, "client's", "opt-thinking")
            with Horizontal(classes="form-row"):
                yield Label("prompt cache")
                yield _select(PROMPT_CACHE_RETENTIONS, "no hint", "opt-prompt-cache")
                yield Label("response cache")
                yield _select(RESPONSE_CACHE_MODES, "configured", "opt-response-cache")
            if self._turn:
                with Horizontal(classes="form-row"):
                    yield Label("temperature")
                    yield Input(type="number", id="opt-temperature", classes="number")
                    yield Label("no fallback")
                    yield Switch(id="opt-no-fallback")
            if self._builtin_tools:
                yield BuiltinToolsPicker()
            yield Input(placeholder="Model pin for this call, as engine:model", id="opt-pin")
            with Horizontal(classes="actions"):
                yield Button("Attach image…", id="opt-attach")
                yield Button("Clear images", id="opt-clear")
                yield Static("", classes="field-label", id="opt-images")

    # ── reading ──────────────────────────────────────────────────────

    def options(self, *, own_tools: bool = False) -> PromptOptions:
        """The options set. ``own_tools`` is for a call that also offers the
        app's own tools, which some built-in tools cannot share a turn with."""
        extra = {}
        if self._turn:
            extra = {
                "temperature": parse_temperature(self.query_one("#opt-temperature", Input).value),
                "no_fallback": self.query_one("#opt-no-fallback", Switch).value,
            }
        if self._builtin_tools:
            extra.update(self.query_one(BuiltinToolsPicker).selection(own_tools=own_tools))
        return PromptOptions(
            system_prompt=self.query_one("#opt-system", Input).value.strip(),
            max_response_tokens=parse_positive(
                self.query_one("#opt-max-tokens", Input).value, "Max tokens", int
            ),
            request_timeout_seconds=parse_positive(
                self.query_one("#opt-timeout", Input).value, "The timeout", float
            ),
            thinking=_chosen(self.query_one("#opt-thinking", Select)),
            prompt_cache=_chosen(self.query_one("#opt-prompt-cache", Select)),
            response_cache=_chosen(self.query_one("#opt-response-cache", Select)),
            model_pin=self.query_one("#opt-pin", Input).value.strip(),
            images=tuple(self._images),
            **extra,
        )

    # ── the model's built-in tools ───────────────────────────────────

    def engine_changed(self) -> None:
        """The engine or model changed: the picker's list no longer applies."""
        if self._builtin_tools:
            self.query_one(BuiltinToolsPicker).engine_changed(
                expanded=not self.query_one(Collapsible).collapsed
            )

    @on(Collapsible.Expanded)
    def _opened(self) -> None:
        if self._builtin_tools:
            self.query_one(BuiltinToolsPicker).check()

    # ── filling ──────────────────────────────────────────────────────

    def set_system_prompt(self, text: str) -> None:
        self.query_one("#opt-system", Input).value = text

    def attach(self, path: Path) -> None:
        self._images.append(path)
        self._refresh()

    def _refresh(self) -> None:
        names = ", ".join(path.name for path in self._images)
        self.query_one("#opt-images", Static).update(names)
        try:
            labels = self.options().labels()
        except ValueError:
            labels = ["a value needs fixing"]
        title = "Options: " + ", ".join(labels) if labels else "Options"
        self.query_one(Collapsible).title = title

    @on(Input.Changed)
    @on(Select.Changed)
    @on(Switch.Changed)
    def _changed(self) -> None:
        self._refresh()

    @on(Button.Pressed, "#opt-clear")
    def _clear(self, event: Button.Pressed) -> None:
        event.stop()
        self._images.clear()
        self._refresh()

    @on(Button.Pressed, "#opt-attach")
    def _pick_image(self, event: Button.Pressed) -> None:
        event.stop()
        options = [(path.name, path) for path in samples.sample_image_paths()]
        options.append(("Another file…", OTHER_FILE))
        self.app.push_screen(ChoiceModal("Attach an image", options), self._image_chosen)

    def _image_chosen(self, choice: Path | str | None) -> None:
        if choice is None:
            return
        if choice != OTHER_FILE:
            self.attach(choice)
            return

        def typed(text: str | None) -> None:
            if not text:
                return
            path = Path(text).expanduser()
            if path.is_file():
                self.attach(path)
            else:
                self.app.notify(f"No file at {path}.", severity="warning")

        self.app.push_screen(
            TextModal("Image file", message="A PNG, JPEG, GIF, or WebP path."), typed
        )
