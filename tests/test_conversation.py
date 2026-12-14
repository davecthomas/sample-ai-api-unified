"""Conversation screen tests: chat turn, tool-use loop, and async — all offline.

A fake completions client returns real AITurnResult objects, so the screen's
rendering and the caller-owned tool loop are exercised without a network call.
"""

import asyncio
import threading

import pytest

pytest.importorskip("ai_api_unified")

import ai_api_unified as aiu  # noqa: E402
from textual.widgets import Button, Input, Static  # noqa: E402

from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402

# offline_env (COMPLETIONS_ENGINE configured, no I/O) comes from tests/conftest.py.


def _turn(text=None, tool_calls=None, finish="complete"):
    return aiu.AITurnResult(
        text=text,
        tool_calls=tool_calls or [],
        finish_reason=aiu.AIFinishReason(finish),
        raw_content={"role": "assistant"},
        usage=aiu.AITokenUsage(
            input_tokens=10, output_tokens=5, cached_input_tokens=0, total_tokens=15
        ),
    )


class _FakeCaps:
    def __init__(self, *, tool=True, async_=True):
        self.supports_tool_use = tool
        self.supports_async = async_


class _FakeClient:
    """Returns queued turns and records how the screen drove the loop."""

    # Mirrors the real client's reserved provider_options key.
    PROVIDER_OPTION_RETRY_POLICY = "retry_policy"

    def __init__(self, turns, caps):
        self._turns = list(turns)
        self.capabilities = caps
        self.model_name = "fake-model"
        self.sent = []
        self.built_results = []

    def send_conversation(self, system_prompt, messages, *, tools=None, **kwargs):
        self.sent.append(
            {
                "system": system_prompt,
                "messages": list(messages),
                "tools": tools,
                "kwargs": kwargs,
            }
        )
        return self._turns.pop(0)

    def send_conversation_streaming(self, system_prompt, messages, **kwargs):
        """Yields the next turn's text a word at a time, then the turn."""
        self.sent.append(
            {"system": system_prompt, "messages": list(messages), "stream": True, "kwargs": kwargs}
        )
        turn = self._turns.pop(0)
        yield aiu.AIConversationStreamEvent(thinking="Weighing it. ")
        for word in (turn.text or "").split(" "):
            yield aiu.AIConversationStreamEvent(text=word + " ")
        yield aiu.AIConversationStreamEvent(turn=turn)

    async def asend_conversation(self, system_prompt, messages, **kwargs):
        self.sent.append({"system": system_prompt, "messages": list(messages), "async": True})
        return self._turns.pop(0)

    def extend_messages_with_turn(self, messages, turn):
        messages.append({"role": "assistant", "content": turn.text or "", "_turn": True})
        return messages

    def build_tool_result_message(self, *, tool_call_id, result, is_error=False):
        message = {"role": "tool", "tool_call_id": tool_call_id, "result": result}
        self.built_results.append(message)
        return message


@pytest.fixture()
def install_client(monkeypatch):
    def install(turns, *, tool=True, async_=True):
        client = _FakeClient(turns, _FakeCaps(tool=tool, async_=async_))
        monkeypatch.setattr(
            aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: client)
        )
        return client

    return install


async def _open(pilot):
    pilot.app.show_screen("conversation")
    await pilot.pause()
    return pilot.app.query_one("ConversationScreen")


def _rendered(screen) -> str:
    return str(screen.query_one("#result", Static).renderable)


async def test_send_turn_appends_transcript_and_usage(offline_env, install_client):
    client = install_client([_turn(text="A Merkle tree hashes pairs up to one root.")])
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "What is a Merkle tree?"
        await pilot.click("#send")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = _rendered(screen)
        assert "You:" in out and "What is a Merkle tree?" in out
        assert "Assistant:" in out and "hashes pairs up to one root" in out
        assert "finish complete" in out and "10 in / 5 out" in out
        assert client.sent[0]["system"].startswith("You are a concise")


async def test_tool_use_loop_executes_and_feeds_result_back(offline_env, install_client):
    tool_call = aiu.AIToolCall(id="t1", name="lookup_ticket", input={"ticket_id": "VL-123"})
    client = install_client(
        [
            _turn(tool_calls=[tool_call], finish="tool_use"),
            _turn(text="Ticket VL-123 is in progress, assigned to Dana."),
        ],
        tool=True,
    )
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        await pilot.click("#tool")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = _rendered(screen)
        assert "tool call" in out and "lookup_ticket" in out
        assert "tool result" in out and "in progress" in out
        assert "Ticket VL-123 is in progress" in out
        # The caller-owned loop fed the executed tool result back to the model.
        assert client.built_results and client.built_results[0]["result"]["status"] == "in progress"


async def test_tool_use_gated_when_unsupported(offline_env, install_client):
    install_client([], tool=False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        await pilot.click("#tool")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "supports_tool_use" in _rendered(screen)


async def test_chat_turn_requires_tool_use_capability(offline_env, install_client):
    # send_conversation requires supports_tool_use even without tools, so plain
    # chat must gate on it too rather than surface a raw provider error.
    install_client([], tool=False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hello"
        await pilot.click("#send")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "supports_tool_use" in _rendered(screen)
        assert screen._messages == []  # nothing committed on a gated turn


async def test_failed_turn_does_not_wedge_history(offline_env, monkeypatch):
    class _Boom:
        capabilities = _FakeCaps(tool=True)
        model_name = "fake-model"

        def send_conversation(self, *a, **k):
            raise RuntimeError("transient network error")

    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: _Boom()))
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hi"
        await pilot.click("#send")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        # The failed turn left no orphan user message to break the next turn.
        assert screen._messages == []
        assert "transient network error" in _rendered(screen)
        assert screen._busy is False


async def test_stream_turn_shows_pieces_then_keeps_the_turn(offline_env, install_client):
    client = install_client([_turn(text="streamed reply here")])
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        shown = []
        set_result = screen.set_result
        screen.set_result = lambda widget, text: (shown.append(text), set_result(widget, text))
        screen.query_one("#message", Input).value = "hello"
        await pilot.click("#stream")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        # The pane showed the reasoning and the text before the turn finished.
        live = [text for text in shown if "▌" in text]
        assert any("Thinking: Weighing it." in text for text in live)
        assert any("streamed reply" in text and "here" not in text for text in live)
        out = _rendered(screen)
        assert "streamed reply here" in out and "send_conversation_streaming" in out
        assert "finish complete" in out and "Thinking" not in out
        assert client.sent[0]["stream"] is True
        assert client.sent[0]["kwargs"]["max_response_tokens"] == 1024
        # The finished turn joins the history, as a sent turn does.
        assert screen._messages[-1]["_turn"] is True
        assert screen._transcript == [("you", "hello"), ("assistant", "streamed reply here")]


async def test_stream_error_after_text_keeps_the_text(offline_env, monkeypatch):
    class _Breaks:
        capabilities = _FakeCaps(tool=True)
        model_name = "fake-model"

        def send_conversation_streaming(self, *a, **k):
            yield aiu.AIConversationStreamEvent(text="A partial ans")
            raise aiu.AiProviderRequestError("The stream ended before the turn finished.")

    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: _Breaks()))
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hi"
        await pilot.click("#stream")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = _rendered(screen)
        assert "A partial ans" in out and "ended before the turn finished" in out
        assert out.index("A partial ans") < out.index("ended before")
        assert "▌" not in out
        # The failed turn left the history as it was.
        assert screen._messages == [] and screen._transcript == []
        assert screen._busy is False


async def test_stop_ends_a_streamed_turn_and_keeps_the_history(offline_env, monkeypatch):
    first_piece, resume = threading.Event(), threading.Event()

    class _Slow:
        capabilities = _FakeCaps(tool=True)
        model_name = "fake-model"
        closed = False

        def send_conversation_streaming(self, *a, **k):
            try:
                yield aiu.AIConversationStreamEvent(text="Once ")
                first_piece.set()
                resume.wait(5)
                yield aiu.AIConversationStreamEvent(text="upon")
                yield aiu.AIConversationStreamEvent(turn=_turn(text="Once upon"))
            except GeneratorExit:
                _Slow.closed = True
                raise

    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: _Slow()))
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "tell me a story"
        await pilot.click("#stream")
        await asyncio.to_thread(first_piece.wait, 5)
        await pilot.pause()
        stop = screen.query_one("#stop", Button)
        assert not stop.disabled
        stop.press()
        await pilot.pause()
        resume.set()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = _rendered(screen)
        assert _Slow.closed
        assert "Once" in out and "upon" not in out and "not added to the history" in out
        # The stopped turn left the history and the message as they were.
        assert screen._messages == [] and screen._transcript == []
        assert screen.query_one("#message", Input).value == "tell me a story"
        assert screen._busy is False and stop.disabled


async def test_pii_middleware_blocks_conversation(offline_env, monkeypatch, install_client):
    from sample_ai_api_unified import middleware_profile as mp

    install_client([_turn(text="unused")])
    monkeypatch.setattr(
        mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile(pii=mp.PiiProfile(enabled=True))
    )
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hi"
        await pilot.click("#send")
        await pilot.pause()
        assert "PII redaction" in _rendered(screen)
        assert screen._messages == []


async def test_async_turn_runs_on_event_loop(offline_env, install_client):
    install_client([_turn(text="async reply here")], async_=True)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hello"
        await pilot.click("#async")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = _rendered(screen)
        assert "async reply here" in out and "asend_conversation" in out


async def test_async_gated_when_unsupported(offline_env, install_client):
    install_client([], async_=False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hello"
        await pilot.click("#async")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "no async client" in _rendered(screen)


async def test_fail_fast_turn_sends_per_call_timeout_and_retry_override(
    offline_env, install_client
):
    """The per-call knobs (library 2.14/2.15): request_timeout_seconds plus the
    reserved retry_policy key in provider_options, for this call only."""
    from sample_ai_api_unified.tui.screens.conversation import FAIL_FAST_TIMEOUT_SECONDS

    client = install_client([_turn(text="quick reply")])
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hello"
        await pilot.click("#failfast")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        kwargs = client.sent[0]["kwargs"]
        assert kwargs["request_timeout_seconds"] == FAIL_FAST_TIMEOUT_SECONDS
        assert kwargs["provider_options"] == {"retry_policy": "none"}
        out = _rendered(screen)
        assert "quick reply" in out and "one attempt" in out


async def test_capability_error_reads_as_a_capability_note(offline_env, monkeypatch):
    """A typed capability error is a verified gap, not a failure, so it renders
    yellow with the gate explained rather than as a red provider error."""

    class _Gated:
        capabilities = _FakeCaps(tool=True)
        model_name = "fake-model"
        PROVIDER_OPTION_RETRY_POLICY = "retry_policy"

        def send_conversation(self, *a, **k):
            raise aiu.AiProviderCapabilityUnsupportedError(
                "per-call timeouts are not supported by this engine"
            )

    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: _Gated()))
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hi"
        await pilot.click("#failfast")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = _rendered(screen)
        assert "This engine does not do that" in out and "Unexpected" not in out
        assert "per-call timeouts are not supported" in out


async def test_conversation_gates_on_completions(offline_env, monkeypatch):
    monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hi"
        await pilot.click("#send")
        await pilot.pause()
        assert "openai: no OpenAI credentials (OPENAI_API_KEY)" in _rendered(screen)


async def test_reset_clears_history(offline_env, install_client):
    client = install_client([_turn(text="hi")])
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = await _open(pilot)
        screen.query_one("#message", Input).value = "hello"
        await pilot.click("#send")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert screen._messages  # a turn accumulated
        await pilot.click("#reset")
        await pilot.pause()
        assert screen._messages == []
        assert "cleared" in _rendered(screen).lower()
        assert client  # fake was used
