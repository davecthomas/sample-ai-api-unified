"""The engine bar every capability screen shows: engine, model, and pickers."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("ai_api_unified")

from textual.widgets import Button, Input, Static  # noqa: E402

from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402
from sample_ai_api_unified.tui.modals import ChoiceModal, OnboardingModal, TextModal  # noqa: E402
from sample_ai_api_unified.tui.widgets import EngineBar  # noqa: E402


async def _wait_for(pilot, predicate, attempts: int = 200) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause(0.01)
    raise AssertionError("timed out")


def _line(screen) -> str:
    return str(screen.query_one(".engine-line", Static).renderable)


@pytest.fixture
def completions_env(offline_env, monkeypatch):
    # setenv records the originals, so teardown undoes the bar's own writes.
    monkeypatch.setenv("COMPLETIONS_ENGINE", "google-gemini")
    monkeypatch.setenv("COMPLETIONS_MODEL_NAME", "gemini-4-carbon")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")


async def test_the_bar_shows_the_engine_and_model(completions_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        assert _line(screen) == "engine: google-gemini · model: gemini-4-carbon"


async def test_a_custom_model_id_is_saved(completions_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen.query_one(EngineBar).query_one("#model", Button).press()
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, ChoiceModal))
        labels = [label for label, _ in pilot.app.screen._options]
        assert "● gemini-4-carbon" in labels and labels[-1] == "  Custom model…"
        pilot.app.screen.dismiss(pilot.app.screen._options[-1][1])
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, TextModal))
        pilot.app.screen.query_one("#text-value", Input).value = "gemini-5-preview"
        await pilot.click("#ok")
        await pilot.pause()
        assert os.environ["COMPLETIONS_MODEL_NAME"] == "gemini-5-preview"
        assert "model: gemini-5-preview" in _line(screen)


async def test_an_engine_without_keys_opens_the_key_form(completions_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        changes: list[str] = []
        screen.engine_changed = lambda: changes.append(os.environ["COMPLETIONS_ENGINE"])
        screen.query_one(EngineBar).query_one("#engine", Button).press()
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, ChoiceModal))
        labels = [label for label, _ in pilot.app.screen._options]
        assert "claude · no Anthropic credentials" in labels
        pilot.app.screen.dismiss("claude")
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, OnboardingModal))
        pilot.app.screen.dismiss(False)
        await pilot.pause()
        assert changes == ["claude"]
        assert "engine: claude" in _line(screen)
        assert "claude: no Anthropic credentials (ANTHROPIC_API_KEY)" in _line(screen)


async def test_an_empty_input_is_asked_for(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        assert screen.require_text("   ", "a prompt") is None
        await pilot.pause()
        assert "Enter a prompt first." in screen._last_result
        assert screen.require_text("  hi ", "a prompt") == "hi"


async def test_a_screen_without_a_capability_has_no_bar(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("providers")
        await pilot.pause()
        assert not pilot.app.query_one("ProvidersScreen").query(EngineBar)
