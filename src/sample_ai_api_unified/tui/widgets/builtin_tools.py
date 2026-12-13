"""The built-in tools picker: a switch for each tool the provider can run for
the current model, such as web search, and the limits that model accepts.

Which tools a model has is on ``client.capabilities.builtin_tools``, and what
they accept on ``capabilities.builtin_tool_options``. The library has no
lookup by engine and model, because a client's host matters too, so
``check()`` builds a client on a worker thread. Building one can call the
network, so the options panel calls it when it opens rather than at startup.
The answer is kept for each engine and model.
"""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Input, Label, Static, Switch

from ... import errors, readiness, state
from ...prompt_options import parse_domains, parse_positive

CAPABILITY = "completions"

#: Kinds and options a model offers, as their string values.
Offer = tuple[tuple[str, ...], tuple[str, ...]]


def _key() -> tuple[str, str]:
    return state.current_engine(CAPABILITY), state.current_model(CAPABILITY)


class BuiltinToolsPicker(Vertical):
    DEFAULT_CLASSES = "builtin-tools"

    def __init__(self) -> None:
        super().__init__()
        self._offers: dict[tuple[str, str], Offer] = {}
        self._shown_for: tuple[str, str] | None = None
        self._options: tuple[str, ...] = ()

    def compose(self) -> ComposeResult:
        with Horizontal(classes="form-row"):
            yield Label("built-in tools")
            yield Horizontal(id="builtin-kinds")
            yield Static("", classes="field-label", id="builtin-status")
        with Horizontal(classes="form-row", id="builtin-limits"):
            yield Label("max uses", classes="max-uses")
            yield Input(type="integer", id="builtin-max-uses", classes="number max-uses")
            yield Label("allowed domains", classes="domains")
            yield Input(placeholder="pypi.org", id="builtin-allowed", classes="domains")
            yield Label("blocked domains", classes="domains")
            yield Input(id="builtin-blocked", classes="domains")

    def on_mount(self) -> None:
        self.query_one("#builtin-limits").display = False

    # ── finding the model's tools ────────────────────────────────────

    def check(self) -> None:
        """Show the current model's tools, building a client to find them."""
        key = _key()
        if key in self._offers:
            self._show(key, self._offers[key])
            return
        reason = readiness.engine_unready(CAPABILITY, key[0])
        if reason:
            self._status(reason)
            return
        self._status("checking this model…")
        self.run_worker(
            lambda: self._find(key),
            thread=True,
            exclusive=True,
            group="builtin-tools",
            exit_on_error=False,
        )

    def _find(self, key: tuple[str, str]) -> None:
        from ai_api_unified import AIFactory

        try:
            caps = AIFactory.get_ai_completions_client().capabilities
        except Exception as error:  # noqa: BLE001 - a failed check only leaves the picker empty
            described = errors.report(error, action="Reading the model's built-in tools")
            self.app.call_from_thread(self._status, described.headline)
            return
        offer = (
            tuple(kind.value for kind in caps.builtin_tools),
            tuple(option.value for option in caps.builtin_tool_options),
        )
        self.app.call_from_thread(self._remember, key, offer)

    def _remember(self, key: tuple[str, str], offer: Offer) -> None:
        self._offers[key] = offer
        if self.is_mounted and key == _key():
            self._show(key, offer)

    def engine_changed(self, *, expanded: bool) -> None:
        self._clear()
        if expanded:
            self.check()

    # ── showing them ─────────────────────────────────────────────────

    def _status(self, text: str) -> None:
        self.query_one("#builtin-status", Static).update(text)

    def _clear(self) -> None:
        self._shown_for = None
        self._options = ()
        self.query_one("#builtin-kinds").remove_children()
        self.query_one("#builtin-limits").display = False
        self._status("")

    def _show(self, key: tuple[str, str], offer: Offer) -> None:
        if self._shown_for == key:
            return
        self._clear()
        kinds, options = offer
        self._shown_for = key
        self._options = options
        self.query_one("#builtin-kinds").mount_all(
            widget
            for kind in kinds
            for widget in (Label(kind.replace("_", " ")), Switch(name=kind, classes="builtin-kind"))
        )
        if not kinds:
            self._status("none on this model")
        limits = self.query_one("#builtin-limits")
        limits.display = bool(kinds) and ("max_uses" in options or "domain_filters" in options)
        for widget in limits.query(".max-uses"):
            widget.display = "max_uses" in options
        for widget in limits.query(".domains"):
            widget.display = "domain_filters" in options

    # ── reading ──────────────────────────────────────────────────────

    def selection(self) -> dict[str, Any]:
        """The PromptOptions fields for the switched-on tools."""
        kinds = tuple(switch.name for switch in self.query(".builtin-kind") if switch.value)
        if not kinds:
            return {}
        if self._shown_for != _key():
            self.check()
            raise ValueError("The model changed. Pick its built-in tools again.")
        chosen: dict[str, Any] = {"builtin_tools": kinds}
        if "max_uses" in self._options:
            chosen["builtin_max_uses"] = parse_positive(
                self.query_one("#builtin-max-uses", Input).value, "Max uses", int
            )
        if "domain_filters" in self._options:
            allowed = parse_domains(self.query_one("#builtin-allowed", Input).value)
            blocked = parse_domains(self.query_one("#builtin-blocked", Input).value)
            if allowed and blocked:
                raise ValueError("Set allowed domains or blocked domains, not both.")
            chosen["allowed_domains"] = allowed
            chosen["blocked_domains"] = blocked
        return chosen
