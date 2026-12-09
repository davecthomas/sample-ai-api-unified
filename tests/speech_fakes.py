"""Fakes for the speech-to-speech tests: a scripted session and an audio
device whose mic the test feeds by hand."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any

from sample_ai_api_unified import speech


def event(kind: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=kind, **fields)


def transcript(role: str, text: str, final: bool = True) -> SimpleNamespace:
    return event("transcript", role=role, text=text, final=final)


class FakeSession:
    """Yields scripted events, then waits until closed, like a live session."""

    def __init__(self, script: list[Any], *, error: Exception | None = None) -> None:
        self.script = script
        self.error = error
        self.sent: list[bytes] = []
        self.tool_results: list[tuple[str, Any, bool]] = []
        self.closed = asyncio.Event()
        self.close_calls = 0
        self.usage = None
        self.end_reason = None
        self.duration_seconds = 1.0

    async def send_audio(self, pcm: bytes) -> None:
        self.sent.append(pcm)

    async def send_tool_result(self, call_id: str, result: Any, *, is_error: bool = False):
        self.tool_results.append((call_id, result, is_error))

    async def events(self):
        for event in self.script:
            await asyncio.sleep(0)
            yield event
        if self.error is not None:
            raise self.error
        await self.closed.wait()

    async def close(self) -> None:
        self.close_calls += 1
        self.end_reason = self.end_reason or "client"
        self.closed.set()


class FakeClient:
    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.opened_with: Any = None

    async def open_session(self, config: Any) -> FakeSession:
        self.opened_with = config
        return self.session


class FakeAudio:
    """Records the mic callback; the test feeds it chunks."""

    def __init__(self, *, fail: Exception | None = None) -> None:
        self.fail = fail
        self.on_mic: Any = None
        self.playback: speech.PlaybackBuffer | None = None
        self.closed = False

    @contextlib.contextmanager
    def _streams(self):
        try:
            yield self
        finally:
            self.closed = True

    def open(self, *, input_rate, output_rate, on_mic, playback):
        if self.fail is not None:
            raise self.fail
        self.on_mic, self.playback = on_mic, playback
        return self._streams()


CONFIG = SimpleNamespace(
    input_format=SimpleNamespace(sample_rate_hertz=16000),
    output_format=SimpleNamespace(sample_rate_hertz=24000),
)
CHUNK = int(16000 * speech.CHUNK_SECONDS) * 2  # bytes in one 32 ms mic chunk


async def until(predicate, timeout: float = 2.0) -> None:
    """Waits for ``predicate`` to hold, yielding to the event loop."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.005)
