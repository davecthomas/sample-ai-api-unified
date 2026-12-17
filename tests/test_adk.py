"""The ADK agent and its screen, offline.

A scripted ADK model (``tests/adk_fakes.py``) stands in for ``UnifiedLlm``;
the runner, the agent, the tool, and the SQLite session store are ADK's own.
"""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("ai_api_unified")
pytest.importorskip("google.adk")

from google.adk.events import Event  # noqa: E402
from google.genai import types  # noqa: E402
from textual.widgets import Input, Static, Switch  # noqa: E402

from adk_fakes import METADATA, WeatherLlm, tool_results, usage  # noqa: E402
from sample_ai_api_unified import adk_agent, paths  # noqa: E402
from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402
from sample_ai_api_unified.tui.screens import adk as adk_screen  # noqa: E402


def _run(llm, db_path, session_id, message, **kwargs):
    turn = adk_agent.Turn(message)
    return adk_agent.run_turn(
        llm, turn, session_id=session_id, db_path=db_path, stream=False, **kwargs
    )


# ── the tool ─────────────────────────────────────────────────────────


def test_the_weather_tool_is_the_same_on_every_call():
    assert adk_agent.get_weather(" lisbon ") == {"city": "Lisbon", "temp_c": 17, "sky": "sunny"}
    assert adk_agent.get_weather("Atlantis") == adk_agent.get_weather("atlantis")


# ── the UnifiedLlm options ───────────────────────────────────────────


def test_a_pin_names_the_engine_and_model():
    llm = adk_agent.make_llm(adk_agent.AgentOptions(pin="claude:claude-haiku-4-5"))
    assert llm.model == "ai-api-unified/claude:claude-haiku-4-5"
    assert not llm.provider_options


def test_one_attempt_turns_off_the_sdk_retries():
    llm = adk_agent.make_llm(adk_agent.AgentOptions(one_attempt=True))
    assert llm.model == "ai-api-unified"
    assert llm.provider_options == {"retry_policy": "none"}


# ── turns on the session store ───────────────────────────────────────


async def test_a_new_llm_continues_from_the_stored_session(tmp_path):
    db = tmp_path / "sessions.db"
    session = await adk_agent.new_session(db)

    first = await _run(WeatherLlm(), db, session.id, "What is the weather in Lisbon?")
    second_llm = WeatherLlm()
    turn = adk_agent.Turn(adk_agent.DEMO_FOLLOW_UP)
    second = await adk_agent.run_turn(
        second_llm, turn, session_id=session.id, db_path=db, stream=True
    )

    assert [part.function_call.name for part in first.turn.events[0].content.parts] == [
        "get_weather"
    ]
    # The second model read the first turn's tool result from the store.
    assert tool_results(second_llm.requests[0])[-1]["temp_c"] == 17
    assert second.turn.events[-1].content.parts[0].text == "You asked about Lisbon; it was 17°C."
    assert not second.stopped
    # 2 messages, a tool call, its result, and 2 answers.
    assert len(second.session.events) == 6


async def test_a_streamed_turn_shows_its_text_as_it_arrives(tmp_path):
    db = tmp_path / "sessions.db"
    session = await adk_agent.new_session(db)
    await _run(WeatherLlm(), db, session.id, "What is the weather in Oslo?")
    seen: list[str] = []

    turn = adk_agent.Turn("And what did the tool say?")
    await adk_agent.run_turn(
        WeatherLlm(),
        turn,
        session_id=session.id,
        db_path=db,
        stream=True,
        on_progress=lambda running: seen.append(running.text),
    )

    assert seen[:2] == ["You ", "You asked "]
    # The whole answer replaces the pieces.
    assert seen[-1] == "" and turn.text == ""
    assert turn.events[-1].content.parts[0].text == "You asked about Oslo; it was -3°C."


async def test_stop_ends_the_turn_and_the_session_keeps_only_the_message(tmp_path):
    db = tmp_path / "sessions.db"
    session = await adk_agent.new_session(db)
    await _run(WeatherLlm(), db, session.id, "What is the weather in Lisbon?")
    stop = threading.Event()

    turn = adk_agent.Turn("Remind me?")
    result = await adk_agent.run_turn(
        WeatherLlm(),
        turn,
        session_id=session.id,
        db_path=db,
        stream=True,
        stop=stop,
        on_progress=lambda running: stop.set(),
    )

    assert result.stopped
    assert turn.text == "You "
    last = result.session.events[-1]
    assert last.author == "user" and last.content.parts[0].text == "Remind me?"


async def test_the_latest_session_is_the_one_updated_last(tmp_path):
    db = tmp_path / "sessions.db"
    assert await adk_agent.latest_session(db) is None
    older = await adk_agent.new_session(db)
    await adk_agent.new_session(db)
    await _run(WeatherLlm(), db, older.id, "What is the weather in Tokyo?")

    latest = await adk_agent.latest_session(db)

    assert latest.id == older.id
    assert len(latest.events) == 4


# ── rendering ────────────────────────────────────────────────────────


def _answer(meta=None, **fields) -> Event:
    return Event(
        author=adk_agent.AGENT_NAME,
        content=types.Content(role="model", parts=[types.Part(text="Sunny.")]),
        custom_metadata=meta,
        **fields,
    )


def test_the_served_line_reads_the_library_metadata():
    line = adk_agent.served(_answer(METADATA, usage_metadata=usage(1200, 34)))
    assert line == "claude · claude-haiku-4-5 (anthropic) · 1,200 in / 34 out tokens · $0.001000"


def test_the_served_line_names_a_pin_or_a_router_tier():
    pinned = {"ai_api_unified": {**METADATA["ai_api_unified"], "model_pin": "claude:x"}}
    routed = {
        "ai_api_unified": {
            "provider_engine": "openai",
            "model_name": "gpt-6.2-sol",
            "provider": "openai",
            "route_tier": "fast",
            "route_method": "classifier",
        }
    }
    assert "pinned to claude:x" in adk_agent.served(_answer(pinned))
    line = adk_agent.served(_answer(routed))
    assert line == "openai · gpt-6.2-sol · router tier fast by classifier · unpriced"


def test_an_event_the_library_did_not_answer_has_no_served_line():
    assert adk_agent.served(_answer()) == ""


def test_the_turn_summary_counts_calls_and_totals_the_cost():
    turn = adk_agent.Turn("hi")
    call = types.Part(function_call=types.FunctionCall(name="get_weather", args={}))
    turn.events = [
        Event(
            author="a",
            content=types.Content(role="model", parts=[call]),
            custom_metadata=METADATA,
        ),
        _answer(METADATA),
        _answer({"ai_api_unified": {"provider_engine": "claude", "model_name": "m"}}),
    ]
    assert adk_agent.turn_summary(turn) == (
        "This turn: 3 model calls, 1 tool call, $0.002000 (1 unpriced)"
    )


def test_the_transcript_escapes_markup_in_messages():
    event = Event(author="user", content=types.Content(role="user", parts=[types.Part(text="[/]")]))
    assert adk_agent.transcript([event]) == "[b]You:[/b] \\[/]"


# ── the screen ───────────────────────────────────────────────────────


@pytest.fixture()
def scripted(monkeypatch):
    """Every UnifiedLlm the screen makes is a WeatherLlm; returns the options
    each was made with."""
    made: list[adk_agent.AgentOptions] = []

    def make(options):
        made.append(options)
        return WeatherLlm()

    monkeypatch.setattr(adk_agent, "make_llm", make)
    return made


async def _open(pilot):
    pilot.app.show_screen("adk")
    await pilot.pause()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    return pilot.app.query_one(adk_screen.AdkScreen)


async def _settle(pilot):
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


def _rendered(screen) -> str:
    return str(screen.query_one("#result", Static).renderable)


async def test_an_empty_store_says_how_to_start(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        assert "press Demo" in _rendered(screen)
        assert screen._session_id is None


async def test_the_demo_runs_two_turns_on_one_new_session(offline_env, scripted):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        await pilot.click("#demo")
        await _settle(pilot)
        out = _rendered(screen)
        assert "→ tool call get_weather" in out and "← tool result get_weather" in out
        assert "You asked about Lisbon; it was 17°C." in out
        assert "claude · claude-haiku-4-5 (anthropic)" in out
        assert "This turn: 1 model call, 0 tool calls, $0.001000" in out
        assert adk_screen.DEMO_NOTE in out
        assert len(scripted) == 2  # a new UnifiedLlm for each turn
        assert screen._session_id is not None and len(screen._history) == 6


async def test_a_restarted_app_resumes_the_newest_session(offline_env, scripted):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        await _open(pilot)
        await pilot.click("#demo")
        await _settle(pilot)
        session_id = pilot.app.query_one(adk_screen.AdkScreen)._session_id

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        assert screen._session_id == session_id
        out = _rendered(screen)
        assert "Resumed" in out and "You asked about Lisbon" in out
        assert paths.ADK_SESSIONS_PATH.name in out


async def test_a_typed_turn_carries_the_switches_and_clears_the_box(offline_env, scripted):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#pin", Switch).value = True
        screen.query_one("#one-attempt", Switch).value = True
        screen.query_one("#message", Input).value = "What is the weather in Tokyo?"
        await pilot.click("#send")
        await _settle(pilot)
        [options] = scripted
        assert options.pin.startswith("google-gemini:") and options.one_attempt
        assert screen.query_one("#message", Input).value == ""
        assert "Tokyo" in _rendered(screen)


async def test_new_session_starts_over(offline_env, scripted):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        await pilot.click("#demo")
        await _settle(pilot)
        await pilot.click("#new")
        await pilot.pause()
        assert screen._session_id is None and screen._history == []
        assert "starts a session" in _rendered(screen)


async def test_a_failed_turn_keeps_the_session_and_reports_the_error(offline_env, monkeypatch):
    import ai_api_unified as aiu

    class FailingLlm(WeatherLlm):
        async def generate_content_async(self, llm_request, stream=False):
            raise aiu.AiProviderRequestError("busy", status_code=503)
            yield  # an async generator, like the real model

    monkeypatch.setattr(adk_agent, "make_llm", lambda options: FailingLlm())
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hello"
        await pilot.click("#send")
        await _settle(pilot)
        out = _rendered(screen)
        assert "The provider refused the request (HTTP 503" in out
        assert "You: hello" in out
        assert screen._session_id is not None
        assert screen.query_one("#message", Input).value == "hello"


async def test_pii_redaction_blocks_the_agent(offline_env, scripted, monkeypatch):
    from sample_ai_api_unified import middleware_profile as mp

    monkeypatch.setattr(
        mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile(pii=mp.PiiProfile(enabled=True))
    )
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        await pilot.click("#demo")
        await _settle(pilot)
        assert "PII redaction" in _rendered(screen)
        assert scripted == []
