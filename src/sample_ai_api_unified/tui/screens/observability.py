"""Observability screen: every library call the app made, by customer and project.

Calls carry the customer and project picked in the sidebar as caller tags
(``call_tags``). This screen reads the events the library logged, from this
session or the saved JSON-lines files, filters them by either tag or both, and
totals the spend per customer and per project (``obs_view``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Label, Select

from ... import call_tags, obs, obs_view
from ... import middleware_profile as mp
from ...call_tags import SPECS, TagSpec
from .base import CapabilityScreen

PERIOD_DAYS = {key: days for key, _label, days in obs_view.PERIODS}


class ObservabilityScreen(CapabilityScreen):
    title_text = "Observability"
    subtitle_text = "Every call the app made, by customer and project, with its cost. Updates live."

    _seen = -1
    _updating = False

    def compose_body(self) -> ComposeResult:
        with Horizontal(classes="form-row"):
            for spec in SPECS:
                yield Label(spec.label)
                yield Select(
                    [(f"any {spec.label}", obs_view.ANY)],
                    value=obs_view.ANY,
                    allow_blank=False,
                    id=f"filter-{spec.tag}",
                )
        with Horizontal(classes="form-row"):
            yield Label("period")
            yield Select(
                [(label, key) for key, label, _days in obs_view.PERIODS],
                value="session",
                allow_blank=False,
                id="period",
            )
            yield Label("show")
            yield Select(
                [(label, key) for key, label in obs_view.KINDS],
                value="all",
                allow_blank=False,
                id="kind",
            )

    def on_mount(self) -> None:
        self.call_after_refresh(self.refresh_view)
        # New events show up on their own while the screen is open.
        self.set_interval(1.0, self._tick)

    # ── data ─────────────────────────────────────────────────────────

    def _period(self) -> str:
        return str(self.query_one("#period", Select).value)

    def _events(self) -> list[dict[str, Any]]:
        period = self._period()
        if period == "session":
            return obs.records()
        return obs.saved_records(PERIOD_DAYS.get(period))

    def filters(self) -> dict[str, str]:
        return {
            spec.tag: str(self.query_one(f"#filter-{spec.tag}", Select).value) for spec in SPECS
        }

    def _filter_options(self, spec: TagSpec, events: list[dict[str, Any]]) -> list[tuple[str, str]]:
        listed = call_tags.values(spec)
        options = [(f"any {spec.label}", obs_view.ANY)]
        options += [(value, value) for value in listed]
        # A value from an older log that the list no longer holds stays filterable.
        options += [
            (f"{value} (not listed)", value)
            for value in obs_view.seen_values(events, spec.tag)
            if value not in listed
        ]
        options.append((f"no {spec.label}", obs_view.UNTAGGED))
        return options

    def _update_filter_options(self, events: list[dict[str, Any]]) -> None:
        self._updating = True
        try:
            for spec in SPECS:
                select = self.query_one(f"#filter-{spec.tag}", Select)
                options = self._filter_options(spec, events)
                if options == getattr(select, "_sample_options", None):
                    continue
                keep = select.value
                select.set_options(options)
                select._sample_options = options  # type: ignore[attr-defined]
                values = [value for _label, value in options]
                select.value = keep if keep in values else obs_view.ANY
        finally:
            self._updating = False

    def _warnings(self) -> list[str]:
        if not call_tags.supported():
            return [
                "This library has no caller tags; they need ai-api-unified 4.11 or later "
                "(make use-pypi)."
            ]
        profile = mp.read_profile()
        warnings = []
        if not profile.observability.enabled:
            warnings.append(
                "The observability middleware is off, so calls log no events. Turn it on "
                "on the Middleware screen."
            )
        elif not profile.observability.emit_cost:
            warnings.append(
                "Cost events are off, so spend reads $0. Turn on emit cost on the "
                "Middleware screen."
            )
        if not call_tags.current_tags():
            warnings.append(
                "No customer or project is picked in the sidebar, so new calls log " "without them."
            )
        return warnings

    def _jsonl(self) -> Path | None:
        path = obs.jsonl_path()
        if not path.exists():
            return None
        try:
            return Path(os.path.relpath(path))
        except ValueError:
            return path

    # ── display ──────────────────────────────────────────────────────

    def refresh_view(self) -> None:
        if not self.is_mounted:
            return
        self._seen = obs.record_count()
        events = self._events()
        self._update_filter_options(events)
        self.set_result(
            "result",
            obs_view.render(
                events,
                self.filters(),
                str(self.query_one("#kind", Select).value),
                with_date=self._period() != "session",
                jsonl=self._jsonl(),
                warnings=self._warnings(),
            ),
        )

    def _tick(self) -> None:
        if obs.record_count() != self._seen:
            self.refresh_view()

    @on(Select.Changed)
    def _on_filter(self) -> None:
        if not self._updating:
            self.refresh_view()
