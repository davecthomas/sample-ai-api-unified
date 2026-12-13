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
from textual.widgets import Button, Input, Label, Select

from ... import classify, readiness, state
from ...classification_cases import CASES, CASES_BY_KEY, KIND_LABELS, Case, own_text_item
from .base import CapabilityScreen

CAPABILITY = classify.CAPABILITY
NO_ENGINE = (
    "[yellow]No classifier has credentials yet. Add a Google Gemini API key, an "
    "OpenAI key, a TypeSafe key, or an Anthropic key on the Providers screen.[/yellow]"
)


class ClassificationScreen(CapabilityScreen):
    title_text = "Classification"
    subtitle_text = "Pick one option, answer yes or no, or place on a scale, with probabilities."
    capability = CAPABILITY

    def compose_body(self) -> ComposeResult:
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

    def on_mount(self) -> None:
        # set_result skips a screen that is not mounted yet, so wait a frame.
        self.call_after_refresh(self._show_case)

    # ── display ──────────────────────────────────────────────────────

    def _case(self) -> Case:
        return CASES_BY_KEY[str(self.query_one("#case", Select).value)]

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

    def _items(self, case: Case) -> list | None:
        """The inputs to classify, or None after explaining why it cannot run."""
        own = self.query_one("#own-text", Input).value.strip()
        if own:
            return [own_text_item(own)]
        if case.has_images and not self.require_ready("completions"):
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
        if not self.require_ready():
            return
        engine = state.current_engine(CAPABILITY)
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
        if all(readiness.engine_unready(CAPABILITY, s) for s in classify.COMPARE_ENGINES):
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
