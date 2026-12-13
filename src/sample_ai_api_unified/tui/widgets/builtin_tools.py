"""The built-in tools picker: a switch for each tool the provider runs for the
current model, with that tool's own settings under it once it is on.

The rows come from ``capabilities.builtin_tool_specs`` (see
``sample_ai_api_unified.builtin_tools``), so a kind the library adds later
shows up here with no change. Each option's field follows its spec type: a
switch for a boolean, and a text field for the rest, with the option's
description as the placeholder. A required option is marked, and a call
without it stops before it is sent.

``check()`` finds the model's tools on a worker thread, because it builds a
client. The options panel calls it when it opens, not at startup.
"""

from __future__ import annotations

from typing import Any

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Input, Label, Static, Switch

from ... import builtin_tools, errors, readiness
from ...builtin_tools import CAPABILITY, label, name


def _field(kind: str, option: Any) -> Widget:
    field_name = f"{kind}:{option.name}"
    if name(option.type) == "boolean":
        field: Widget = Switch(name=field_name, classes="builtin-option")
    else:
        field = Input(placeholder=option.description, name=field_name, classes="builtin-option")
    field.tooltip = option.description
    return field


def _tool(spec: Any) -> Vertical:
    """A tool's switch and description, then its settings, hidden until on."""
    kind = name(spec.kind)
    description = spec.description + (" (beta)" if spec.beta else "")
    rows = [
        Horizontal(
            Label(label(option.name) + (" (required)" if option.required else "")),
            _field(kind, option),
            classes="form-row",
        )
        for option in spec.options
    ]
    settings = Vertical(*rows, classes="builtin-settings", id=f"builtin-settings-{kind}")
    settings.display = False
    return Vertical(
        Horizontal(
            Switch(name=kind, classes="builtin-kind"),
            Label(label(kind), classes="builtin-name"),
            Static(escape(description), classes="builtin-description"),
            classes="builtin-head",
        ),
        settings,
        classes="builtin-tool",
    )


class BuiltinToolsPicker(Vertical):
    DEFAULT_CLASSES = "builtin-tools"

    def __init__(self) -> None:
        super().__init__()
        self._shown_for: builtin_tools.Key | None = None
        self._specs: dict[str, Any] = {}

    def compose(self) -> ComposeResult:
        with Horizontal(classes="form-row"):
            yield Label("built-in tools")
            yield Static("", classes="field-label", id="builtin-status")
        yield Vertical(id="builtin-list")

    # ── finding the model's tools ────────────────────────────────────

    def check(self) -> None:
        """Show the current model's tools, building a client to find them."""
        key = builtin_tools.key()
        specs = builtin_tools.cached(key)
        if specs is not None:
            self._show(key, specs)
            return
        reason = readiness.engine_unready(CAPABILITY, key[0])
        if reason:
            self._clear()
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

    def _find(self, key: builtin_tools.Key) -> None:
        try:
            specs = builtin_tools.find(key)
        except Exception as error:  # noqa: BLE001 - a failed check only leaves the picker empty
            described = errors.report(error, action="Reading the model's built-in tools")
            self.app.call_from_thread(self._failed, described.short(160))
            return
        self.app.call_from_thread(self._found, key, specs)

    def _failed(self, text: str) -> None:
        self._clear()
        self._status(text)

    def _found(self, key: builtin_tools.Key, specs: dict[str, Any]) -> None:
        if self.is_mounted and key == builtin_tools.key():
            self._show(key, specs)

    def engine_changed(self, *, expanded: bool) -> None:
        self._clear()
        if expanded:
            self.check()

    # ── showing them ─────────────────────────────────────────────────

    def _status(self, text: str) -> None:
        self.query_one("#builtin-status", Static).update(escape(text))

    def _clear(self) -> None:
        self._shown_for = None
        self._specs = {}
        self.query_one("#builtin-list").remove_children()
        self._status("")

    def _show(self, key: builtin_tools.Key, specs: dict[str, Any]) -> None:
        if self._shown_for == key:
            return
        self._clear()
        offered = builtin_tools.offered(specs)
        self._shown_for = key
        self._specs = {name(spec.kind): spec for spec in offered}
        self.query_one("#builtin-list").mount_all(_tool(spec) for spec in offered)
        if not offered:
            self._status("none on this model")

    @on(Switch.Changed, ".builtin-kind")
    def _toggled(self, event: Switch.Changed) -> None:
        spec = self._specs.get(event.switch.name or "")
        if spec is not None and spec.options:
            self.query_one(f"#builtin-settings-{name(spec.kind)}").display = event.value

    # ── reading ──────────────────────────────────────────────────────

    def selection(self, *, own_tools: bool = False) -> dict[str, Any]:
        """The ``PromptOptions`` field for the tools switched on.

        ``own_tools`` is for a call that also offers the app's own tools,
        which some kinds cannot share a turn with. Raises ValueError with a
        message for the user.
        """
        kinds = [switch.name for switch in self.query(".builtin-kind") if switch.value]
        if not kinds:
            return {}
        if self._shown_for != builtin_tools.key():
            self.check()
            raise ValueError("The model or its tool lists changed. Pick its built-in tools again.")
        if own_tools:
            alone = [label(kind) for kind in kinds if not self._specs[kind].with_own_tools]
            if alone:
                raise ValueError(
                    f"On this model, {', '.join(alone)} cannot share a turn with the app's "
                    "own tools. Turn them off for the tool-use demo."
                )
        fields = {field.name: field for field in self.query(".builtin-option")}
        entries = []
        for kind in kinds:
            values: dict[str, Any] = {}
            missing = []
            for option in self._specs[kind].options:
                field = fields[f"{kind}:{option.name}"]
                if isinstance(field, Switch):
                    value = True if field.value else None
                else:
                    value = builtin_tools.parse(option, field.value)
                if value is not None:
                    values[option.name] = value
                elif option.required:
                    missing.append(label(option.name))
            if missing:
                raise ValueError(f"{label(kind).capitalize()} needs {', '.join(missing)}.")
            entries.append(builtin_tools.entry(kind, values))
        return {"builtin_tools": tuple(entries)}
