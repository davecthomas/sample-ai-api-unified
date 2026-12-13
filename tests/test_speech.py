"""The speech-to-speech session loop, transcript, and playback buffer.

Offline: a fake session stands in for Nova Sonic and a fake audio device for
the mic and speakers, so no network, AWS credentials, or PortAudio is needed.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from speech_fakes import CHUNK, CONFIG, FakeAudio, FakeClient, FakeSession
from speech_fakes import event as _event
from speech_fakes import transcript as _transcript
from speech_fakes import until as _until

from ai_api_unified.speech_to_speech import AISpeechToSpeechSessionClosedError

from sample_ai_api_unified import speech

# ── playback buffer ──────────────────────────────────────────────────


def test_playback_buffer_pads_underrun_with_silence():
    buffer = speech.PlaybackBuffer()
    buffer.write(b"\x01\x02")
    assert buffer.read(4) == b"\x01\x02\x00\x00"
    assert buffer.read(2) == b"\x00\x00"


def test_playback_buffer_clear_drops_unplayed_audio():
    buffer = speech.PlaybackBuffer()
    buffer.write(b"\x01" * 10)
    buffer.clear()
    assert len(buffer) == 0


# ── transcript ───────────────────────────────────────────────────────


def test_final_replaces_the_preview_it_confirms():
    transcript = speech.Transcript()
    transcript.add("user", "what time is it", True)
    transcript.add("assistant", "It is noon.", False)
    transcript.add("assistant", "Anything else?", False)
    assert [line.state for line in transcript.lines] == ["final", "preview", "preview"]
    transcript.add("assistant", "It is noon.", True)
    assert [(line.text, line.state) for line in transcript.lines[1:]] == [
        ("It is noon.", "final"),
        ("Anything else?", "preview"),
    ]


def test_interrupt_cuts_unspoken_previews_and_a_late_final_settles_one():
    transcript = speech.Transcript()
    transcript.add("assistant", "A long story about", False)
    transcript.interrupt()
    assert transcript.lines[0].state == "cut"
    transcript.add("assistant", "A long", True)
    assert (transcript.lines[0].text, transcript.lines[0].state) == ("A long", "final")


def test_a_final_never_settles_an_earlier_reply():
    transcript = speech.Transcript()
    transcript.add("assistant", "first reply", False)
    transcript.add("user", "next question", True)
    transcript.add("assistant", "second reply", True)
    assert [(line.text, line.state) for line in transcript.lines] == [
        ("first reply", "preview"),
        ("next question", "final"),
        ("second reply", "final"),
    ]


def test_render_escapes_markup_and_dims_previews():
    transcript = speech.Transcript()
    transcript.add("user", "say [bold]hi[/bold]", True)
    transcript.add("assistant", "hi", False)
    rendered = transcript.render()
    assert "say \\[bold]hi\\[/bold]" in rendered
    assert "[dim]hi[/dim]" in rendered
    assert transcript.plain() == "you: say [bold]hi[/bold]\nmodel: hi"


def test_blank_transcripts_are_ignored():
    transcript = speech.Transcript()
    transcript.add("assistant", "   ", True)
    assert transcript.lines == []


# ── tools ────────────────────────────────────────────────────────────


def test_time_tool_answers_and_unknown_tools_error():
    result, is_error = speech.run_tool(speech.TIME_TOOL_NAME, {})
    assert not is_error and "local_time" in result
    result, is_error = speech.run_tool("launch_rockets", {})
    assert is_error and "launch_rockets" in result["error"]


def test_time_tool_definition():
    pytest.importorskip("ai_api_unified")
    tool = speech.time_tool()
    assert tool.name == speech.TIME_TOOL_NAME
    assert tool.input_schema["type"] == "object"


def test_format_clock():
    assert speech.format_clock(0) == "0:00"
    assert speech.format_clock(65.9) == "1:05"
    assert speech.format_clock(480) == "8:00"


# ── the session loop ─────────────────────────────────────────────────


async def test_conversation_streams_mic_plays_reply_and_answers_tools():
    usage = SimpleNamespace(input_speech_tokens=10, output_speech_tokens=20)
    session = FakeSession(
        [
            _transcript("user", "what time is it"),
            _transcript("assistant", "Let me check.", final=False),
            _event("audio", audio=b"\x05\x06"),
            _event(
                "tool_call",
                tool_call=SimpleNamespace(id="t1", name=speech.TIME_TOOL_NAME, input={}),
            ),
            _event("turn_end"),
            _transcript("assistant", "Let me check.", final=True),
            _event("usage", usage=usage),
        ]
    )
    audio = FakeAudio()
    changes: list[str] = []
    live = speech.LiveConversation(
        FakeClient(session), CONFIG, audio, on_change=lambda: changes.append(live.status)
    )
    # No speaker drains the reply here, so the echo guard would keep the mic off.
    live.echo_guard = False
    task = asyncio.create_task(live.run())
    await _until(lambda: audio.on_mic is not None)
    audio.on_mic(b"\x01\x00" * (CHUNK // 2))
    await _until(lambda: live.usage is usage)
    await _until(lambda: session.sent)
    assert session.sent[0] == b"\x01\x00" * (CHUNK // 2)
    assert session.tool_results and session.tool_results[0][0] == "t1"
    assert "local_time" in session.tool_results[0][1]
    assert len(live.playback) == 2  # reply audio queued for the speaker
    assert [(line.role, line.state) for line in live.transcript.lines] == [
        ("user", "final"),
        ("assistant", "final"),
        ("note", "final"),
    ]
    live.stop()
    await asyncio.wait_for(task, 2)
    assert session.close_calls >= 1
    assert audio.closed
    assert live.status == "ended"
    assert len(live.playback) == 0
    assert "listening" in changes and "closing" in changes


async def test_muted_mic_sends_silence_of_the_same_length():
    session = FakeSession([])
    audio = FakeAudio()
    live = speech.LiveConversation(FakeClient(session), CONFIG, audio)
    live.muted = True
    task = asyncio.create_task(live.run())
    await _until(lambda: audio.on_mic is not None)
    audio.on_mic(b"\x7f\x7f" * (CHUNK // 2))
    await _until(lambda: session.sent)
    assert session.sent[0] == b"\x00" * CHUNK
    live.stop()
    await asyncio.wait_for(task, 2)


async def test_interruption_clears_queued_reply_audio():
    session = FakeSession(
        [
            _transcript("assistant", "A very long answer", final=False),
            _event("audio", audio=b"\x01" * 100),
            _event("interrupted"),
        ]
    )
    audio = FakeAudio()
    live = speech.LiveConversation(FakeClient(session), CONFIG, audio)
    task = asyncio.create_task(live.run())
    await _until(lambda: any(line.role == "note" for line in live.transcript.lines))
    assert len(live.playback) == 0
    assert live.transcript.lines[0].state == "cut"
    live.stop()
    await asyncio.wait_for(task, 2)


async def test_provider_error_is_raised_after_the_session_closes():
    session = FakeSession([], error=RuntimeError("stream failed"))
    audio = FakeAudio()
    live = speech.LiveConversation(FakeClient(session), CONFIG, audio)
    with pytest.raises(RuntimeError, match="stream failed"):
        await asyncio.wait_for(live.run(), 2)
    assert session.close_calls >= 1
    assert audio.closed


async def test_audio_device_error_still_closes_the_session():
    session = FakeSession([])
    live = speech.LiveConversation(
        FakeClient(session), CONFIG, FakeAudio(fail=OSError("PortAudio library not found"))
    )
    with pytest.raises(OSError, match="PortAudio"):
        await asyncio.wait_for(live.run(), 2)
    assert session.close_calls == 1
    assert live.status == "ended"


async def test_cancelling_the_worker_closes_the_session():
    session = FakeSession([])
    audio = FakeAudio()
    live = speech.LiveConversation(FakeClient(session), CONFIG, audio)
    task = asyncio.create_task(live.run())
    await _until(lambda: audio.on_mic is not None)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session.close_calls == 1
    assert audio.closed


# ── echo guard ───────────────────────────────────────────────────────


def test_playback_is_playing_until_the_tail_passes():
    buffer = speech.PlaybackBuffer(tail_seconds=0.05)
    assert not buffer.is_playing
    buffer.write(b"\x01\x00" * 4)
    assert buffer.is_playing  # queued
    buffer.read(8)
    assert buffer.is_playing  # the speaker has it; its sound is still in the room
    time.sleep(0.06)
    assert not buffer.is_playing


async def test_echo_guard_sends_silence_while_the_reply_plays():
    session = FakeSession([_event("audio", audio=b"\x05\x06" * 100)])
    audio = FakeAudio()
    live = speech.LiveConversation(FakeClient(session), CONFIG, audio)
    live.playback = speech.PlaybackBuffer(tail_seconds=0.05)
    task = asyncio.create_task(live.run())
    await _until(lambda: len(live.playback) > 0)
    voice = b"\x7f\x7f" * (CHUNK // 2)
    audio.on_mic(voice)
    await _until(lambda: len(session.sent) == 1)
    assert session.sent[0] == b"\x00" * CHUNK  # the mic would hear the model
    live.playback.read(len(live.playback))  # the speaker plays the rest
    await asyncio.sleep(0.06)  # and the room falls quiet
    audio.on_mic(voice)
    await _until(lambda: len(session.sent) == 2)
    assert session.sent[1] == voice
    live.stop()
    await asyncio.wait_for(task, 2)


async def test_echo_guard_off_lets_the_user_talk_over_the_reply():
    session = FakeSession([_event("audio", audio=b"\x05\x06" * 100)])
    audio = FakeAudio()
    live = speech.LiveConversation(FakeClient(session), CONFIG, audio)
    live.echo_guard = False
    task = asyncio.create_task(live.run())
    await _until(lambda: len(live.playback) > 0)
    voice = b"\x7f\x7f" * (CHUNK // 2)
    audio.on_mic(voice)
    await _until(lambda: session.sent)
    assert session.sent[0] == voice
    live.stop()
    await asyncio.wait_for(task, 2)


# ── a session the provider ends ──────────────────────────────────────


class ProviderEndedSession(FakeSession):
    """Ends on the provider's side, as at Nova Sonic's time limit: sends then
    raise the library's closed-session error while queued events drain."""

    def __init__(self, script, *, end_reason: str = "time_limit") -> None:
        super().__init__(script)
        self.provider_ended = False
        self.provider_end_reason = end_reason
        self.closed_error = AISpeechToSpeechSessionClosedError

    async def send_audio(self, pcm: bytes) -> None:
        if self.provider_ended:
            raise self.closed_error("The provider ended speech-to-speech session s1")
        await super().send_audio(pcm)

    async def send_tool_result(self, call_id, result, *, is_error=False):
        if self.provider_ended:
            raise self.closed_error("The provider ended speech-to-speech session s1")
        await super().send_tool_result(call_id, result, is_error=is_error)

    async def events(self):
        self.provider_ended = True
        self.end_reason = self.provider_end_reason
        for event in self.script:
            await asyncio.sleep(0.02)  # events still queued after the end
            yield event


async def test_mic_send_after_the_provider_ends_is_a_normal_end():
    pytest.importorskip("ai_api_unified.speech_to_speech")
    session = ProviderEndedSession([_transcript("assistant", "Goodbye.")])
    audio = FakeAudio()
    live = speech.LiveConversation(FakeClient(session), CONFIG, audio)
    task = asyncio.create_task(live.run())
    await _until(lambda: audio.on_mic is not None)
    audio.on_mic(b"\x01\x00" * (CHUNK // 2))
    await asyncio.wait_for(task, 2)  # no error raised
    assert live.status == "ended"
    assert session.end_reason == "time_limit"
    assert [line.text for line in live.transcript.lines] == ["Goodbye."]


async def test_tool_result_after_the_provider_ends_is_dropped():
    pytest.importorskip("ai_api_unified.speech_to_speech")
    call = SimpleNamespace(id="t1", name=speech.TIME_TOOL_NAME, input={})
    session = ProviderEndedSession([_event("tool_call", tool_call=call)], end_reason="idle")
    live = speech.LiveConversation(FakeClient(session), CONFIG, FakeAudio())
    await asyncio.wait_for(live.run(), 2)
    assert session.tool_results == []
    assert live.transcript.lines[0].role == "note"


def test_every_library_end_reason_has_words():
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from ai_api_unified import speech_to_speech as library

    reasons = {
        library.SESSION_END_CLIENT,
        library.SESSION_END_TIME_LIMIT,
        library.SESSION_END_IDLE,
        library.SESSION_END_PROVIDER_CLOSED,
        library.SESSION_END_ERROR,
    }
    assert reasons == set(speech.END_REASONS)
