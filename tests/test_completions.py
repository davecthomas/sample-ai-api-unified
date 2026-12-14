"""The Completions screen, its options panel, and the result summary. All
offline: the factory returns a fake client."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

pytest.importorskip("ai_api_unified")

import ai_api_unified as aiu  # noqa: E402
from ai_api_unified.ai_base import AIPromptResult, AITokenUsage  # noqa: E402
from ai_api_unified.middleware.request_cost import (  # noqa: E402
    AIRequestCostLineItem,
    AIRequestCostReport,
)
from ai_api_unified.thinking import AIThinkingLevel, AIThinkingResolution  # noqa: E402
from textual.widgets import Button, Input, Select  # noqa: E402

from sample_ai_api_unified import middleware_profile as mp  # noqa: E402
from sample_ai_api_unified import results  # noqa: E402
from sample_ai_api_unified.prompt_options import PromptOptions  # noqa: E402
from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402

# offline_env comes from tests/conftest.py.


def _line(*, engine="google-gemini", model="gemini-x", served=True, reason=None):
    return AIRequestCostLineItem(
        call_id=f"{engine}-{model}",
        provider=engine,
        provider_engine=engine,
        model=model,
        operation="completion",
        role="attempt",
        served=served,
        fallback_reason=reason,
        outcome="ok" if served else "error",
    )


def _result(text="hello there", *, calls=(), **fields) -> AIPromptResult:
    cost = AIRequestCostReport(
        request_id="req_1",
        operation="completion",
        status="ok",
        started_at_utc=datetime.now(timezone.utc),
        elapsed_ms=5,
        total_usd=Decimal("0.000123"),
        calls=list(calls) or [_line()],
    )
    defaults = {
        "provider": "google",
        "provider_engine": "google-gemini",
        "model_name": "gemini-x",
        "usage": AITokenUsage(input_tokens=12, output_tokens=4),
    }
    return AIPromptResult(text=text, cost=cost, **{**defaults, **fields})


class _Caps:
    def __init__(self, *, async_=True, counting=True):
        self.supports_async = async_
        self.supports_token_counting = counting


class _Client:
    def __init__(self, *, result=None, chunks=("Use the ", "[/INST] ", "token."), **caps):
        self.capabilities = _Caps(**caps)
        self.model_name = "gemini-x"
        self._result = result or _result()
        self._chunks = chunks
        self.calls: list[dict] = []

    def send_prompt_with_result(self, prompt, **kwargs):
        self.calls.append({"method": "send", "prompt": prompt, **kwargs})
        return self._result

    async def asend_prompt_with_result(self, prompt, **kwargs):
        self.calls.append({"method": "asend", "prompt": prompt, **kwargs})
        return self._result

    def send_prompt_streaming(self, prompt, *, other_params=None):
        self.calls.append({"method": "stream", "prompt": prompt, "other_params": other_params})
        return iter(self._chunks)

    def count_tokens(self, prompt, *, other_params=None):
        self.calls.append({"method": "count", "prompt": prompt, "other_params": other_params})
        return 42


@pytest.fixture
def client(monkeypatch):
    fake = _Client()
    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: fake))
    monkeypatch.setattr(mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile())
    return fake


async def _screen(pilot, prompt="Explain a Merkle tree."):
    pilot.app.show_screen("completions")
    await pilot.pause()
    screen = pilot.app.query_one("CompletionsScreen")
    screen.query_one("#prompt", Input).value = prompt
    return screen


async def _press(pilot, button: str) -> None:
    pilot.app.query_one("CompletionsScreen").query_one(button).press()
    await pilot.pause()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


# ── sending ───────────────────────────────────────────────────────────


async def test_send_shows_the_reply_and_how_it_was_served(offline_env, client):
    client._result = _result("code: [/foo] and [bold]x")
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot, "hi [/x]")
        await _press(pilot, "#send")
        out = screen._last_result
        assert "hi [/x]" in out and "code: [/foo] and [bold]x" in out
        assert "google-gemini · gemini-x · 12 in / 4 out tokens · $0.000123" in out
        assert client.calls[0]["method"] == "send"


async def test_empty_prompt_asks_for_one(offline_env, client):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot, "  ")
        await _press(pilot, "#send")
        assert "Enter a prompt" in screen._last_result
        assert client.calls == []


async def test_missing_credentials_are_named(offline_env, client, monkeypatch):
    monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        assert "no OpenAI credentials (OPENAI_API_KEY)" in screen._last_result
        assert client.calls == []


async def test_options_reach_the_call(offline_env, client):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        screen.query_one("#opt-system", Input).value = "Be terse."
        screen.query_one("#opt-max-tokens", Input).value = "64"
        screen.query_one("#opt-timeout", Input).value = "2.5"
        screen.query_one("#opt-thinking", Select).value = "low"
        screen.query_one("#opt-prompt-cache", Select).value = "extended"
        screen.query_one("#opt-response-cache", Select).value = "bypass"
        screen.query_one("#opt-pin", Input).value = "claude:claude-haiku-5-5"
        await _press(pilot, "#send")
        call = client.calls[0]
        assert call["max_response_tokens"] == 64
        assert call["request_timeout_seconds"] == 2.5
        assert call["model"] == "claude:claude-haiku-5-5"
        params = call["other_params"]
        assert params.system_prompt == "Be terse."
        assert params.thinking.value == "low"
        assert params.prompt_cache.retention.value == "extended"
        assert params.cache == "bypass"
        assert "System prompt:\nBe terse." in screen._last_result


async def test_a_bad_number_is_reported_before_calling(offline_env, client):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        screen.query_one("#opt-max-tokens", Input).value = "0"
        await _press(pilot, "#send")
        assert "Max tokens must be more than 0." in screen._last_result
        assert client.calls == []


async def test_async_send_awaits_the_result_twin(offline_env, client):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#async")
        assert client.calls[0]["method"] == "asend"
        assert "hello there" in screen._last_result


async def test_async_send_needs_an_async_client(offline_env, client):
    client.capabilities.supports_async = False
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#async")
        assert "supports_async is False" in screen._last_result
        assert client.calls == []


# ── streaming ─────────────────────────────────────────────────────────


async def test_stream_renders_chunks_and_passes_options(offline_env, client):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot, "what does [/INST] mean?")
        screen.query_one("#opt-system", Input).value = "Be terse."
        await _press(pilot, "#stream")
        out = screen._last_result
        assert "Use the [/INST] token." in out and "what does [/INST] mean?" in out
        assert "streamed 3 chunks" in out
        assert client.calls[0]["other_params"].system_prompt == "Be terse."


async def test_stream_warns_which_options_it_ignores(offline_env, client, monkeypatch):
    notices: list[str] = []
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        monkeypatch.setattr(pilot.app, "notify", lambda message, **_: notices.append(message))
        await _screen(pilot)
        pilot.app.query_one("CompletionsScreen").query_one("#opt-max-tokens", Input).value = "9"
        await _press(pilot, "#stream")
        assert notices and "max tokens" in notices[0]


async def test_stream_is_refused_while_pii_redaction_is_on(offline_env, client, monkeypatch):
    monkeypatch.setattr(
        mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile(pii=mp.PiiProfile(enabled=True))
    )
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#stream")
        assert "PII redaction" in screen._last_result
        assert client.calls == []


async def test_a_stream_error_is_shown_and_the_app_stays_up(offline_env, client):
    def broken():
        yield "partial "
        raise RuntimeError("stream broke")

    client.send_prompt_streaming = lambda prompt, *, other_params=None: broken()
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#stream")
        assert "stream broke" in screen._last_result
        assert pilot.app.query("CompletionsScreen")


async def test_stop_closes_the_stream_at_its_next_piece(offline_env, client):
    first_piece, resume = threading.Event(), threading.Event()

    class _Stream:
        closed = False

        def __iter__(self):
            yield "Once "
            first_piece.set()
            resume.wait(5)
            yield "upon "
            yield "a time."

        def close(self):
            _Stream.closed = True

    client.send_prompt_streaming = lambda prompt, *, other_params=None: _Stream()
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        stop = screen.query_one("#stop", Button)
        assert stop.disabled  # nothing to stop yet
        screen.query_one("#stream", Button).press()
        await asyncio.to_thread(first_piece.wait, 5)
        await pilot.pause()
        assert not stop.disabled
        stop.press()
        await pilot.pause()
        resume.set()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = screen._last_result
        assert _Stream.closed
        assert "Once" in out and "upon" not in out and "stopped after 1 chunks" in out
        assert "estimated" in out
        assert stop.disabled


# ── counting tokens ───────────────────────────────────────────────────


async def test_count_tokens_uses_the_options(offline_env, client):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot, "measure me")
        screen.query_one("#opt-system", Input).value = "Be terse."
        await _press(pilot, "#count")
        assert "42" in screen._last_result
        assert client.calls[0]["other_params"].system_prompt == "Be terse."


async def test_count_tokens_needs_the_capability(offline_env, client):
    client.capabilities.supports_token_counting = False
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#count")
        assert "supports_token_counting is False" in screen._last_result
        assert client.calls == []


# ── samples ───────────────────────────────────────────────────────────


async def test_a_persona_sample_fills_the_system_prompt(offline_env, client):
    from sample_ai_api_unified import samples

    system, user = samples.SYSTEM_PROMPT_DEMOS[0]
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot, "")
        screen._sample_chosen((system, user))
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert screen.query_one("#opt-system", Input).value == system
        assert client.calls[0]["prompt"] == user
        assert client.calls[0]["other_params"].system_prompt == system


async def test_the_picture_sample_attaches_an_image(offline_env, client, monkeypatch, tmp_path):
    from sample_ai_api_unified import samples
    from sample_ai_api_unified.tui.screens import completions

    picture = tmp_path / "shapes.png"
    picture.write_bytes(b"\x89PNG fake")
    monkeypatch.setattr(samples, "sample_image_paths", lambda: [picture])
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _screen(pilot, "")
        screen._sample_chosen(completions.DESCRIBE_SAMPLE)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        params = client.calls[0]["other_params"]
        assert params.included_data == [b"\x89PNG fake"]
        assert params.included_mime_types == ["image/png"]
        assert "Images: shapes.png" in screen._last_result


# ── PromptOptions ─────────────────────────────────────────────────────


def test_default_options_send_nothing_extra():
    options = PromptOptions()
    kwargs = options.call_kwargs()
    assert kwargs["max_response_tokens"] is None and kwargs["model"] is None
    assert kwargs["other_params"].model_dump(exclude_defaults=True) == {}
    assert options.labels() == [] and options.not_in_params() == []


def test_options_label_what_is_set(tmp_path):
    picture = tmp_path / "a.jpg"
    picture.write_bytes(b"x")
    options = PromptOptions(thinking="high", model_pin="openai:gpt-x", images=(Path(picture),))
    assert options.labels() == ["thinking high", "pinned to openai:gpt-x", "1 image"]
    assert options.params().included_mime_types == ["image/jpeg"]
    assert options.not_in_params() == ["model pin"]


# ── results.summary ───────────────────────────────────────────────────


def test_summary_names_a_pin_cache_hit_thinking_and_flags():
    result = _result(
        model_pin="claude:claude-haiku-5-5",
        cache_hit=True,
        usd_saved=Decimal("0.01"),
        thinking=AIThinkingResolution(
            requested=AIThinkingLevel("high"),
            applied=AIThinkingLevel("medium"),
            exact=False,
            reason="clamped",
        ),
        guardrail_flags=["pii"],
    )
    text = results.summary(result)
    assert "pinned to claude:claude-haiku-5-5" in text
    assert "response cache hit, saved $0.010000" in text
    assert "thinking high applied as medium (clamped)" in text
    assert "guardrail flags: pii" in text and "request req_1" in text


def test_summary_counts_cache_writes_and_estimated_calls():
    usage = AITokenUsage(
        input_tokens=1200,
        output_tokens=40,
        cached_input_tokens=300,
        cache_write_30m_tokens=500,
        cache_write_12h_tokens=100,
    )
    result = _result(usage=usage)
    cost = result.cost.model_copy(update={"estimated_calls": 1})
    text = results.summary(result.model_copy(update={"cost": cost}))
    assert "1,200 in / 40 out tokens (300 cached, 600 written to cache)" in text
    assert "$0.000123 (1 estimated)" in text


def test_summary_names_the_attempts_a_fallback_skipped():
    calls = [
        _line(engine="openai", model="gpt-x", served=False, reason="model_unavailable"),
        _line(),
    ]
    text = results.summary(_result(calls=calls))
    assert "fell back after openai:gpt-x (model_unavailable)" in text


def test_summary_of_a_plain_call_has_no_fallback_line():
    assert "fell back" not in results.summary(_result())
