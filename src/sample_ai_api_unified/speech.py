"""Live speech-to-speech conversations for the Speech-to-speech screen.

The screen owns the widgets. This module owns the session loop, the audio
plumbing, and the transcript, so tests can drive them with a fake client and a
fake audio device.

The library's session is async: ``open_session`` returns a session whose
``send_audio`` takes microphone PCM and whose ``events()`` yields the model's
audio, both sides' transcripts, tool calls, interruptions, and usage. The mic
and speaker callbacks run on PortAudio's threads, so the mic hands each chunk
to the event loop with ``call_soon_threadsafe`` and the speaker drains a
locked buffer.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, ContextManager, Protocol

from rich.markup import escape

from . import errors

# 32 ms of audio per mic chunk, the pacing Nova Sonic is tuned for.
CHUNK_SECONDS: float = 0.032
# How long Stop waits for the session's last events (the final usage report).
CLOSE_WAIT_SECONDS: float = 10.0
# With the echo guard on, how long the mic stays off after the last reply
# audio is handed to the speaker: the device's output latency plus the room's
# echo.
ECHO_TAIL_SECONDS: float = 0.5

DEFAULT_SYSTEM_PROMPT: str = (
    "You are a friendly voice assistant. Keep answers short and conversational."
)
# "default" leaves turn detection to the model.
SENSITIVITIES: tuple[str, ...] = ("default", "high", "medium", "low")

TIME_TOOL_NAME: str = "get_current_time"

# Warn this long before a model with an idle limit (the capabilities'
# idle_timeout_seconds, 295 s on Nova Sonic) ends a session without user
# speech or typing. Silence (mute, the echo guard) does not count as activity.
IDLE_WARNING_SECONDS: float = 60.0

# Why a session ended (`session.end_reason`), for people.
END_REASONS: dict[str, str] = {
    "client": "stopped",
    "time_limit": "reached the model's session limit",
    "idle": "ended after a long silence",
    "provider_closed": "the provider ended it",
    "error": "ended by an error",
}


def session_closed_error() -> tuple[type[BaseException], ...]:
    """The library's closed-session error, as an ``except`` tuple.

    Once the provider ends a session (its time limit, an idle timeout), every
    send raises it, and ``events()`` reports why. Empty on a library without
    speech-to-speech, where no session can exist.
    """
    try:
        from ai_api_unified.speech_to_speech import AISpeechToSpeechSessionClosedError
    except ImportError:
        return ()
    return (AISpeechToSpeechSessionClosedError,)


def time_tool() -> Any:
    """The demo tool: the local date and time, which the model cannot know."""
    from ai_api_unified import AITool

    return AITool(
        name=TIME_TOOL_NAME,
        description="Get the current local date and time.",
        input_schema={"type": "object", "properties": {}},
    )


def run_tool(name: str, tool_input: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Runs a tool the model called. Returns ``(result, is_error)``."""
    if name == TIME_TOOL_NAME:
        now = datetime.now().astimezone()
        return {"local_time": now.strftime("%A %d %B %Y, %H:%M %Z")}, False
    return {"error": f"unknown tool {name!r}"}, True


def format_clock(seconds: float) -> str:
    """Seconds as m:ss."""
    whole = max(0, int(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


# ── playback ─────────────────────────────────────────────────────────


class PlaybackBuffer:
    """Reply audio waiting to play. The speaker callback drains it from
    PortAudio's thread, so every access holds the lock."""

    def __init__(self, tail_seconds: float = ECHO_TAIL_SECONDS) -> None:
        self._lock = threading.Lock()
        self._buffer = bytearray()
        self._tail_seconds = tail_seconds
        self._last_audio = float("-inf")  # monotonic time of the last real audio read

    def write(self, pcm: bytes) -> None:
        with self._lock:
            self._buffer.extend(pcm)

    def clear(self) -> None:
        """Drops unplayed audio, for when the user talks over the model."""
        with self._lock:
            self._buffer.clear()

    def read(self, byte_count: int) -> bytes:
        """The next ``byte_count`` bytes, padded with silence on underrun."""
        with self._lock:
            chunk = bytes(self._buffer[:byte_count])
            del self._buffer[:byte_count]
            if chunk:
                self._last_audio = time.monotonic()
        return chunk + b"\x00" * (byte_count - len(chunk))

    @property
    def is_playing(self) -> bool:
        """True while reply audio is queued or its sound may still be in the
        room: until ``tail_seconds`` after the speaker took the last of it."""
        with self._lock:
            if self._buffer:
                return True
            return time.monotonic() - self._last_audio < self._tail_seconds

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)


# ── transcript ───────────────────────────────────────────────────────


@dataclass
class TranscriptLine:
    role: str  # "user", "assistant", or "note"
    text: str
    # "final": what was said. "preview": the model's planned reply, sent
    # before its audio. "cut": a preview the user interrupted.
    state: str = "final"
    turn: int = 0


class Transcript:
    """Both sides of the conversation, in order.

    The model sends each part of its reply twice: a preview before the audio
    (``final=False``), then the words it actually spoke (``final=True``) once
    they would have finished playing. A final replaces the oldest preview of
    the current reply still waiting for one, so the transcript shows the
    preview while the model talks and settles on the spoken words.
    """

    def __init__(self) -> None:
        self.lines: list[TranscriptLine] = []
        self._turn = 0
        self._last_role = ""

    def add(self, role: str, text: str, final: bool) -> None:
        text = text.strip()
        if not text:
            return
        if role == "user":
            self.lines.append(TranscriptLine("user", text))
            self._last_role = "user"
            return
        if self._last_role != "assistant":
            self._turn += 1
            self._last_role = "assistant"
        if final:
            for line in self.lines:
                if (
                    line.role == "assistant"
                    and line.turn == self._turn
                    and line.state in ("preview", "cut")
                ):
                    line.text, line.state = text, "final"
                    return
        self.lines.append(
            TranscriptLine("assistant", text, "final" if final else "preview", self._turn)
        )

    def interrupt(self) -> None:
        """Marks the current reply's unspoken previews as cut short."""
        for line in self.lines:
            if line.role == "assistant" and line.turn == self._turn and line.state == "preview":
                line.state = "cut"

    def note(self, text: str) -> None:
        self.lines.append(TranscriptLine("note", text))

    def plain(self) -> str:
        return "\n".join(f"{_LABELS[line.role]} {line.text}" for line in self.lines)

    def render(self) -> str:
        """Rich markup: you in cyan, the model in default text, previews dim."""
        rendered: list[str] = []
        for line in self.lines:
            text = escape(line.text)
            if line.role == "user":
                rendered.append(f"[bold cyan]you[/bold cyan]   {text}")
            elif line.role == "note":
                rendered.append(f"[dim]      {text}[/dim]")
            elif line.state == "final":
                rendered.append(f"[bold]model[/bold] {text}")
            elif line.state == "cut":
                rendered.append(f"[bold]model[/bold] [dim strike]{text}[/dim strike]")
            else:
                rendered.append(f"[bold]model[/bold] [dim]{text}[/dim]")
        return "\n".join(rendered)


_LABELS = {"user": "you:", "assistant": "model:", "note": "  "}


# ── audio device ─────────────────────────────────────────────────────


class AudioDevice(Protocol):
    def open(
        self,
        *,
        input_rate: int,
        output_rate: int,
        on_mic: Callable[[bytes], None],
        playback: PlaybackBuffer,
    ) -> ContextManager[Any]: ...


class SoundDeviceAudio:
    """The default microphone and speakers, through sounddevice (PortAudio)."""

    def open(
        self,
        *,
        input_rate: int,
        output_rate: int,
        on_mic: Callable[[bytes], None],
        playback: PlaybackBuffer,
    ) -> ContextManager[Any]:
        # Imported here: the module needs the PortAudio library, which the
        # rest of the app does not.
        try:
            import sounddevice
        except OSError as error:  # PortAudio is not installed
            raise errors.AudioDeviceError(str(error)) from error

        def mic_callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            on_mic(bytes(indata))

        def speaker_callback(outdata: Any, frames: int, time_info: Any, status: Any) -> None:
            outdata[:] = playback.read(len(outdata))

        stack = contextlib.ExitStack()
        try:
            stack.enter_context(
                sounddevice.RawInputStream(
                    samplerate=input_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=int(input_rate * CHUNK_SECONDS),
                    callback=mic_callback,
                )
            )
            stack.enter_context(
                sounddevice.RawOutputStream(
                    samplerate=output_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=int(output_rate * CHUNK_SECONDS),
                    callback=speaker_callback,
                )
            )
        except sounddevice.PortAudioError as error:
            stack.close()
            raise errors.AudioDeviceError(str(error)) from error
        except BaseException:
            stack.close()
            raise
        return stack


# ── the session loop ─────────────────────────────────────────────────


class LiveConversation:
    """One spoken conversation: mic in, reply out, until stopped.

    ``on_change`` is called on the event loop after anything visible changes
    (transcript, status, usage), so the screen can redraw.
    """

    def __init__(
        self,
        client: Any,
        config: Any,
        audio: AudioDevice,
        on_change: Callable[[], None] = lambda: None,
    ) -> None:
        self.client = client
        self.config = config
        self.audio = audio
        self.on_change = on_change
        self.transcript = Transcript()
        self.playback = PlaybackBuffer()
        self.session: Any = None
        self.usage: Any = None
        self.status = "connecting"
        # While muted the mic sends silence: the model's clock runs on input
        # audio, so the final transcript of a reply arrives only while audio
        # keeps flowing.
        self.muted = False
        # The echo guard also sends silence while the reply plays. Through
        # speakers the mic hears the model, which takes its own voice for the
        # user talking over it, stops, and answers itself. The cost: the user
        # cannot interrupt by voice. With headphones it can be off.
        self.echo_guard = True
        self._closed_error = session_closed_error()
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    @property
    def mic_off(self) -> bool:
        """True when the mic sends silence: muted, or guarding against echo."""
        return self.muted or (self.echo_guard and self.playback.is_playing)

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    async def run(self) -> None:
        """Opens the session and runs it until Stop, a provider end, or an
        error. Raises the session's error, after closing it."""
        loop = asyncio.get_running_loop()
        mic_queue: asyncio.Queue[bytes] = asyncio.Queue()
        input_rate = self.config.input_format.sample_rate_hertz
        output_rate = self.config.output_format.sample_rate_hertz
        silence = b"\x00" * int(input_rate * CHUNK_SECONDS) * 2

        def on_mic(pcm: bytes) -> None:
            loop.call_soon_threadsafe(mic_queue.put_nowait, pcm)

        async def pump_mic() -> None:
            try:
                while True:
                    pcm = await mic_queue.get()
                    await self.session.send_audio(silence[: len(pcm)] if self.mic_off else pcm)
            except self._closed_error:
                # The provider ended the session; events() ends with the reason.
                return

        async def read_events() -> None:
            async for event in self.session.events():
                await self._handle(event)

        self.session = await self.client.open_session(self.config)
        reader = asyncio.create_task(read_events())
        pump: asyncio.Task[None] | None = None
        try:
            with self.audio.open(
                input_rate=input_rate,
                output_rate=output_rate,
                on_mic=on_mic,
                playback=self.playback,
            ):
                self._set_status("listening")
                pump = asyncio.create_task(pump_mic())
                stop = asyncio.create_task(self._stop.wait())
                try:
                    await asyncio.wait({reader, pump, stop}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    pump.cancel()
                    stop.cancel()
        finally:
            # Runs on Stop, on a provider end, on an audio-device error, and
            # when the screen is closed mid-session (the worker is cancelled).
            self._set_status("closing")
            await self.session.close()
            # A timeout leaves the reader to be cancelled; the reader's own
            # error is raised below, after cleanup.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(reader), CLOSE_WAIT_SECONDS)
            if not reader.done():
                reader.cancel()
            self.playback.clear()
            self._set_status("ended")
        for task in (reader, pump):
            if task is not None and task.done() and not task.cancelled() and task.exception():
                raise task.exception()  # type: ignore[misc]

    async def _handle(self, event: Any) -> None:
        kind = event.type
        if kind == "audio":
            self.playback.write(event.audio)
            self._set_status("speaking")
            return  # audio arrives many times a second; no redraw
        if kind == "transcript":
            self.transcript.add(event.role, event.text, event.final)
        elif kind == "interrupted":
            self.playback.clear()
            self.transcript.interrupt()
            self.transcript.note("[interrupted]")
        elif kind == "user_speech_started":
            self.status = "hearing you"
        elif kind == "user_speech_ended":
            self.status = "thinking"
        elif kind == "turn_end":
            # All reply audio has arrived; it may still be playing.
            self.status = "listening"
        elif kind == "usage":
            self.usage = event.usage
        elif kind == "tool_call":
            call = event.tool_call
            result, is_error = run_tool(call.name, call.input or {})
            self.transcript.note(f"[tool {call.name} → {result}]")
            try:
                await self.session.send_tool_result(call.id, result, is_error=is_error)
            except self._closed_error:
                pass  # the session ended first; events() ends with the reason
        self.on_change()

    def _set_status(self, status: str) -> None:
        if self.status != status:
            self.status = status
            self.on_change()
