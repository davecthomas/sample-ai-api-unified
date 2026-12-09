"""Classification screen: choice, yes/no, and scale questions over bundled cases.

``classification_cases`` holds the cases and ``classify`` runs and renders
them; this screen picks the case, the engine, and the model, and shows the
outcome.
"""

from __future__ import annotations

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Input, Label, Select, Static

from ... import catalog, classify, state
from ...classification_cases import CASES, CASES_BY_KEY, KIND_LABELS, Case, own_text_item
from ..modals import ChoiceModal
from .base import CapabilityScreen

CAPABILITY = classify.CAPABILITY
NO_ENGINE = (
    "[yellow]No classifier has credentials yet. Add a Google Gemini API key, an "
    "OpenAI key, a TypeSafe key, or an Anthropic key on the Providers screen.[/yellow]"
)


class ClassificationScreen(CapabilityScreen):
    title_text = "Classification"
    subtitle_text = "Pick one option, answer yes or no, or place on a scale, with probabilities."

    def compose_body(self) -> ComposeResult:
        yield Static("", classes="field-label", id="engine-line")
        with Horizontal(classes="form-row"):
            yield Label("case")
            yield Select(
                [(case.menu_label, case.key) for case in CASES],
                value=CASES[0].key,
                allow_blank=False,
                id="case",
            )
        yield Input(
            placeholder="Or type your own text to ask this case's question about…",
            id="own-text",
        )
        with Horizontal(classes="actions"):
            yield Button("Classify", variant="primary", id="classify")
            yield Button("Compare engines", id="compare")
            yield Button("Engine…", id="engine")
            yield Button("Model…", id="model")

    def on_mount(self) -> None:
        self._show_engine_line()
        # set_result skips a screen that is not mounted yet, so wait a frame.
        self.call_after_refresh(self._show_case)

    # ── display ──────────────────────────────────────────────────────

    def _case(self) -> Case:
        return CASES_BY_KEY[str(self.query_one("#case", Select).value)]

    def _show_engine_line(self) -> None:
        engine = state.current_engine(CAPABILITY)
        if not engine:
            text = "classifier: unset · Classify picks the first engine you have keys for"
        else:
            model = state.current_model(CAPABILITY) or classify.default_model(engine)
            known = catalog.engine_for(CAPABILITY, engine)
            note = f"  [dim]{escape(known.note)}[/dim]" if known and known.note else ""
            text = f"classifier: {escape(engine)} · {escape(model or 'library default')}{note}"
        self.query_one("#engine-line", Static).update(text)

    def _show_case(self) -> None:
        case = self._case()
        lines = [f"[b]{escape(case.title)}[/b]  [dim]{KIND_LABELS[case.kind]}[/dim]"]
        if case.blurb:
            lines.append(f"[dim]{escape(case.blurb)}[/dim]")
        lines += ["", f"Question: {escape(case.question)}"]
        if case.options:
            heading = "Options" if case.kind == "choice" else "Scale, lowest first"
            lines.append(f"{heading}: " + ", ".join(escape(o.value) for o in case.options))
        lines.append("")
        for item in case.items:
            shown = item.image or classify.clip(item.text, 90)
            lines.append(f"  • [b]{escape(item.label)}[/b]  {escape(shown)}")
        if case.has_images:
            completions = state.current_engine("completions") or "the completions engine"
            lines += [
                "",
                "[dim]Classifiers read text only, so each picture is described first by "
                f"{escape(completions)}, and the classifier answers from that "
                "description.[/dim]",
            ]
        lines += [
            "",
            "[dim]Classify asks the engine above. Compare engines asks every classifier "
            "you have keys for.[/dim]",
        ]
        self.set_result("result", "\n".join(lines))

    @on(Select.Changed, "#case")
    def _on_case(self) -> None:
        self._show_case()

    # ── readiness ────────────────────────────────────────────────────

    def _engine(self) -> str | None:
        """The selected engine, picking one with credentials if none is set."""
        engine = state.current_engine(CAPABILITY)
        if engine:
            return engine
        engine = classify.pick_default_engine()
        if engine is None:
            return None
        state.set_engine(CAPABILITY, engine)
        self.app.notify(f"Classifier engine set to {engine}.")
        self._show_engine_line()
        return engine

    def _items(self, case: Case) -> list | None:
        """The inputs to classify, or None after explaining why it cannot run."""
        own = self.query_one("#own-text", Input).value.strip()
        if own:
            return [own_text_item(own)]
        if case.has_images and not self.app.ensure_capability_ready(  # type: ignore[attr-defined]
            "completions"
        ):
            self.set_result(
                "result",
                "[yellow]This case's pictures are described by the completions engine, "
                "which is not configured.[/yellow]",
            )
            return None
        return list(case.items)

    def _description(self, verb: str, case: Case, items: list) -> str:
        detail = f"{verb} {len(items)} item{'s' if len(items) != 1 else ''}"
        if any(item.image for item in items):
            completions = state.current_engine("completions") or "completions"
            detail += f", describing the pictures with {completions} first"
        return detail

    # ── actions ──────────────────────────────────────────────────────

    @on(Button.Pressed, "#classify")
    def _on_classify(self) -> None:
        engine = self._engine()
        if engine is None:
            self.set_result("result", NO_ENGINE)
            return
        reason = classify.engine_unready(engine)
        if reason:
            self.set_result(
                "result",
                f"[yellow]{escape(engine)} {escape(reason)}. Pick another engine with "
                "Engine…, or add the key on the Providers screen.[/yellow]",
            )
            return
        healed = state.heal_retired_model(CAPABILITY)
        if healed is not None:
            old, new = healed
            self.app.notify(f"{old} is retired; switched to {new}.", severity="warning")
            self._show_engine_line()
        case = self._case()
        items = self._items(case)
        if items is None:
            return
        model = state.current_model(CAPABILITY) or classify.default_model(engine)
        self.run_blocking(
            lambda: classify.run_case(case, items, engine, model),
            on_success=lambda run: self.set_result("result", classify.render_run(run)),
            description=f"{self._description('Classifying', case, items)}, on {engine}",
        )

    @on(Button.Pressed, "#compare")
    def _on_compare(self) -> None:
        if not any(classify.engine_unready(s) is None for s in classify.COMPARE_ENGINES):
            self.set_result("result", NO_ENGINE)
            return
        case = self._case()
        items = self._items(case)
        if items is None:
            return
        engine = state.current_engine(CAPABILITY)
        model = state.current_model(CAPABILITY)
        self.run_blocking(
            lambda: classify.compare_case(case, items, engine, model),
            on_success=lambda runs: self.set_result("result", classify.render_compare(case, runs)),
            description=f"{self._description('Comparing engines on', case, items)}",
        )

    @on(Button.Pressed, "#engine")
    def _on_engine(self) -> None:
        current = state.current_engine(CAPABILITY)
        options = []
        for engine in catalog.CAPABILITIES[CAPABILITY].engines:
            reason = classify.engine_unready(engine.selector)
            label = engine.selector
            if engine.selector == current:
                label += " (current)"
            label += f" · {reason}" if reason else f" · {engine.note}"
            options.append((label, engine.selector))

        def picked(selector: str | None) -> None:
            if not selector:
                return
            reason = classify.engine_unready(selector)
            if reason:
                self.set_result(
                    "result",
                    f"[yellow]{escape(selector)} {escape(reason)}. Add the key on the "
                    "Providers screen.[/yellow]",
                )
                return
            state.set_engine(CAPABILITY, selector)
            self._show_engine_line()
            self._show_case()

        self.app.push_screen(ChoiceModal("Classifier engine", options), picked)

    @on(Button.Pressed, "#model")
    def _on_model(self) -> None:
        engine = self._engine()
        known = catalog.engine_for(CAPABILITY, engine) if engine else None
        if known is None or not known.models:
            self.set_result("result", "[yellow]Pick a classifier engine first.[/yellow]")
            return
        current = state.current_model(CAPABILITY) or known.default_model
        options = [
            (f"{model}{' (current)' if model == current else ''}", model) for model in known.models
        ]

        def picked(model: str | None) -> None:
            if model:
                state.set_model(CAPABILITY, model)
                self._show_engine_line()

        self.app.push_screen(ChoiceModal(f"{engine} model", options), picked)
