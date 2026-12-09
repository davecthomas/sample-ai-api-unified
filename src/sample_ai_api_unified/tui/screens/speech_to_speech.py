"""Speech-to-speech screen: a live spoken conversation with Amazon Nova Sonic
or OpenAI Realtime.

The session runs as an async worker on Textual's event loop. ``speech``
owns the session loop, the audio devices, and the transcript; this screen
reads the controls, starts and stops the conversation, and redraws.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any, Callable

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.timer import Timer
from textual.widgets import Button, Input, Label, Select, Static, Switch

from ... import catalog, speech, state
from ..modals import ChoiceModal
from .base import CapabilityScreen, format_call_error

CAPABILITY = "speech_to_speech"
IDLE_HINT = (
    "[dim]Press Start, then speak. Both sides' words appear here, and the line "
    "under the controls shows the running cost.\n\nThe echo guard turns the mic "
    "off while the model talks, so through speakers it does not hear itself. With "
    "headphones, turn it off to interrupt the model by talking over it.[/dim]"
)


def min_python(selector: str) -> tuple[int, int] | None:
    """The oldest Python the engine's extra installs on, from the library's
    registry: Nova Sonic's AWS SDK needs 3.12, OpenAI Realtime runs on 3.11."""
    try:
        from ai_api_unified.ai_provider_registry import get_ai_provider_spec

        return get_ai_provider_spec(CAPABILITY, selector).tuple_min_python
    except Exception:  # noqa: BLE001 - an unknown engine: let the library report it
        return None


def engine_unready(selector: str) -> str:
    """Why the engine cannot start here ("" when it can): an old Python, or
    no credentials for its provider."""
    oldest = min_python(selector)
    if oldest is not None and sys.version_info < oldest:
        return f"needs Python {oldest[0]}.{oldest[1]}"
    provider = catalog.provider_for_engine(CAPABILITY, selector)
    if provider is not None and not catalog.provider_configured(provider):
        return f"no {provider.label} credentials"
    return ""


def build_client() -> Any:
    """The configured speech-to-speech client (engine and model from .env)."""
    from ai_api_unified import AIFactory

    return AIFactory.get_ai_speech_to_speech_client()


def build_voice_client() -> Any:
    """A client for reading the selected model's voices, and nothing else.

    The voices are the library's own catalog, so listing them needs no
    credentials. The library's model check, which build_client runs, needs
    the provider's credentials; this client is built with it off.
    Starting a session still goes through build_client.
    """
    from ai_api_unified import AIFactory

    return AIFactory.get_ai_speech_to_speech_client(
        model_name=state.current_model(CAPABILITY) or None,
        speech_to_speech_engine=state.current_engine(CAPABILITY) or None,
        config={"model_check": {"mode": "off"}},
    )


def _voice_label(voice: Any) -> str:
    gender = f" · {voice.gender}" if voice.gender else ""
    polyglot = " · speaks every language" if voice.polyglot else ""
    # Library 4.5.0: locales a voice speaks besides its own.
    others = getattr(voice, "other_locales", None) or []
    also = f" · also {', '.join(others)}" if others else ""
    return f"{voice.voice_id} · {voice.locale}{gender}{polyglot}{also}"


class SpeechToSpeechScreen(CapabilityScreen):
    title_text = "Speech-to-speech"
    subtitle_text = "A live spoken conversation. On speakers, keep the echo guard on."

    #: Opens the mic and speakers. Tests replace it with a fake device.
    audio_factory: Callable[[], speech.AudioDevice] = speech.SoundDeviceAudio

    _voice_id: str | None = None  # None: the model's default voice
    _live: speech.LiveConversation | None = None
    _timer: Timer | None = None
    _limit_seconds: int | None = None
    # The model's limit on time without user speech; None: it has none.
    _idle_seconds: int | None = None

    def compose_body(self) -> ComposeResult:
        yield Static("", classes="field-label", id="engine-line")
        yield Input(
            value=speech.DEFAULT_SYSTEM_PROMPT,
            placeholder="System prompt",
            id="system-prompt",
        )
        with Horizontal(classes="form-row"):
            yield Label("turn detection")
            yield Select(
                [(option, option) for option in speech.SENSITIVITIES],
                value="default",
                allow_blank=False,
                id="sensitivity",
            )
            yield Label(f"{speech.TIME_TOOL_NAME} tool")
            yield Switch(value=True, id="time-tool")
        with Horizontal(classes="actions"):
            yield Button("Start", variant="primary", id="start")
            yield Button("Stop", variant="error", id="stop", disabled=True)
            yield Button("Engine…", id="engine")
            yield Button("Model…", id="model")
            yield Button("Voice…", id="voice")
        with Horizontal(classes="form-row"):
            yield Label("mute mic")
            yield Switch(value=False, id="mute")
            yield Label("echo guard")
            yield Switch(value=True, id="echo-guard")
        yield Static("", id="s2s-status")

    def on_mount(self) -> None:
        self._show_engine_line()
        # set_result skips a screen that is not mounted yet, so wait a frame.
        self.call_after_refresh(self.set_result, "result", IDLE_HINT)

    def on_unmount(self) -> None:
        # Leaving the screen ends the conversation. Textual cancels the
        # screen's workers too; the session loop closes the session either way.
        if self._live is not None:
            self._live.stop()

    # ── controls ─────────────────────────────────────────────────────

    def _show_engine_line(self) -> None:
        engine = state.current_engine(CAPABILITY) or "unset"
        model = state.current_model(CAPABILITY) or "library default"
        voice = self._voice_id or "model default"
        self.query_one("#engine-line", Static).update(
            f"engine: {engine} · model: {model} · voice: {voice}"
        )

    def _set_running(self, running: bool) -> None:
        self.query_one("#start", Button).disabled = running
        self.query_one("#stop", Button).disabled = not running
        for widget_id in (
            "#engine",
            "#model",
            "#voice",
            "#system-prompt",
            "#sensitivity",
            "#time-tool",
        ):
            self.query_one(widget_id).disabled = running

    def _select_engine(self) -> str:
        """SPEECH_TO_SPEECH_ENGINE has no library default, so first use
        selects the first engine that can start here, or the first engine."""
        selector = state.current_engine(CAPABILITY)
        if selector:
            return selector
        engines = catalog.CAPABILITIES[CAPABILITY].engines
        ready = [engine for engine in engines if not engine_unready(engine.selector)]
        chosen = (ready or list(engines))[0]
        state.set_engine(CAPABILITY, chosen.selector)
        self.app.notify(f"Speech-to-speech engine set to {chosen.selector}.")
        self._show_engine_line()
        return chosen.selector

    def _python_ok(self, selector: str) -> bool:
        oldest = min_python(selector)
        if oldest is not None and sys.version_info < oldest:
            self.set_result(
                "result",
                f"[yellow]{selector} needs Python {oldest[0]}.{oldest[1]} or later; "
                f"this app runs on {sys.version_info.major}.{sys.version_info.minor}. "
                "Pick another engine with Engine….[/yellow]",
            )
            return False
        return True

    def _ready(self) -> bool:
        selector = self._select_engine()
        if not self._python_ok(selector):
            return False
        if self.app.ensure_capability_ready(CAPABILITY):  # type: ignore[attr-defined]
            self._show_engine_line()
            return True
        provider = catalog.provider_for_engine(CAPABILITY, selector)
        label = provider.label if provider else selector
        profile = " (an AWS_PROFILE works)" if provider and provider.key == "aws" else ""
        self.set_result(
            "result",
            f"[yellow]{selector} needs {label} credentials: configure the {label} "
            f"provider on the Providers screen{profile}, or pick another engine "
            "with Engine….[/yellow]",
        )
        return False

    @on(Button.Pressed, "#engine")
    def _pick_engine(self) -> None:
        current = state.current_engine(CAPABILITY)
        options: list[tuple[str, str]] = []
        for engine in catalog.CAPABILITIES[CAPABILITY].engines:
            reason = engine_unready(engine.selector)
            label = engine.selector
            if engine.selector == current:
                label += " (current)"
            label += f" · {reason}" if reason else f" · {engine.note}"
            options.append((label, engine.selector))

        def chosen(selector: str | None) -> None:
            if not selector:
                return
            if selector != current:
                state.set_engine(CAPABILITY, selector)
                # Voices differ by engine; go back to the new model's default.
                self._voice_id = None
                self._show_engine_line()
                # The last session's status was the other engine's.
                self.query_one("#s2s-status", Static).update("")
            # Picking an engine without credentials is allowed: Voice… lists
            # its voices without them. Start checks again.
            reason = engine_unready(selector)
            if not reason:
                self.set_result("result", IDLE_HINT)
                return
            fix = " Add them on the Providers screen." if reason.startswith("no ") else ""
            self.set_result(
                "result", f"[yellow]{selector}: {reason}, so Start will not run yet.{fix}[/yellow]"
            )

        self.app.push_screen(ChoiceModal("Speech-to-speech engine", options), chosen)

    @on(Button.Pressed, "#model")
    def _pick_model(self) -> None:
        selector = state.current_engine(CAPABILITY)
        engine = catalog.engine_for(CAPABILITY, selector) or (
            catalog.CAPABILITIES[CAPABILITY].engines[0]
        )
        current = state.current_model(CAPABILITY)
        options = [
            (f"{'● ' if model == current else '  '}{model}", model) for model in engine.models
        ]

        def chosen(model: str | None) -> None:
            if not model:
                return
            state.set_engine(CAPABILITY, engine.selector, model)
            # Voices differ by model; go back to the new model's default.
            self._voice_id = None
            self._show_engine_line()

        self.app.push_screen(ChoiceModal("Speech-to-speech model", options), chosen)

    @on(Button.Pressed, "#voice")
    def _pick_voice(self) -> None:
        # The voices list without credentials; only Start needs them.
        if not self._python_ok(self._select_engine()):
            return

        def show(client: Any) -> None:
            default = client.capabilities.default_voice_id
            # Cancel dismisses with None, so the default row's value is "".
            options: list[tuple[str, str]] = [(f"model default ({default})", "")]
            options += [(_voice_label(voice), voice.voice_id) for voice in client.list_voices()]

            def chosen(voice_id: str | None) -> None:
                if voice_id is None:
                    return
                self._voice_id = voice_id or None
                self._show_engine_line()
                self.set_result("result", f"Voice: {voice_id or default}. Press Start.")

            # Replace "Loading voices…", which a Cancel would otherwise leave.
            self.set_result("result", IDLE_HINT)
            self.app.push_screen(ChoiceModal(f"{client.model} voices", options), chosen)

        self.run_blocking(build_voice_client, on_success=show, description="Loading voices")

    @on(Switch.Changed, "#mute")
    def _mute_changed(self, event: Switch.Changed) -> None:
        if self._live is not None:
            self._live.muted = event.value
            self._redraw_status()

    @on(Switch.Changed, "#echo-guard")
    def _echo_guard_changed(self, event: Switch.Changed) -> None:
        if self._live is not None:
            self._live.echo_guard = event.value
            self._redraw_status()

    @on(Button.Pressed, "#stop")
    def _stop(self) -> None:
        if self._live is not None:
            self._live.stop()
            self.query_one("#stop", Button).disabled = True

    # ── the conversation ─────────────────────────────────────────────

    @on(Button.Pressed, "#start")
    def _start(self) -> None:
        if self._live is not None or not self._ready():
            return
        system_prompt = self.query_one("#system-prompt", Input).value.strip()
        sensitivity = self.query_one("#sensitivity", Select).value
        use_tool = self.query_one("#time-tool", Switch).value
        voice_id = self._voice_id
        self._set_running(True)
        self.set_result("result", "[dim]Connecting…[/dim]")

        async def converse() -> None:
            from ai_api_unified.speech_to_speech import AISpeechSessionConfig

            live: speech.LiveConversation | None = None
            try:
                # Building the client can read credentials from disk (AWS).
                client = await asyncio.to_thread(build_client)
                capabilities = client.capabilities
                config = AISpeechSessionConfig(
                    system_prompt=system_prompt or speech.DEFAULT_SYSTEM_PROMPT,
                    voice_id=voice_id,
                    turn_detection_sensitivity=(
                        sensitivity
                        if sensitivity != "default"
                        and capabilities.supports_turn_detection_sensitivity
                        else None
                    ),
                    tools=(
                        [speech.time_tool()] if use_tool and capabilities.supports_tool_use else []
                    ),
                )
                live = speech.LiveConversation(
                    client, config, self.audio_factory(), on_change=self._redraw
                )
                live.muted = self.query_one("#mute", Switch).value
                live.echo_guard = self.query_one("#echo-guard", Switch).value
                self._live = live
                self._limit_seconds = capabilities.max_session_seconds
                # Library 4.6: Nova Sonic ends a silent session at 295 s.
                self._idle_seconds = getattr(capabilities, "idle_timeout_seconds", None)
                self._timer = self.set_interval(0.5, self._redraw_status)
                if use_tool and not capabilities.supports_tool_use:
                    live.transcript.note(f"[{client.model} takes no tools; the time tool is off]")
                await live.run()
            except Exception as error:  # noqa: BLE001 - report any provider/device error
                self._finish(live, error)
                return
            self._finish(live, None)

        self.run_worker(converse(), exclusive=False, exit_on_error=False)

    def _finish(self, live: speech.LiveConversation | None, error: BaseException | None) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self._live = None
        if not self.is_mounted:
            return
        self._set_running(False)
        transcript = live.transcript.render() if live is not None else ""
        parts = [transcript] if transcript else []
        if error is not None:
            parts.append(format_call_error(error) + _device_hint(error))
        self.set_result("result", "\n\n".join(parts) or "[dim]No speech was heard.[/dim]")
        self._redraw_status(live, ended=True)

    def _redraw(self) -> None:
        live = self._live
        if live is None or not self.is_mounted:
            return
        body = live.transcript.render() or "[dim]Listening… start speaking.[/dim]"
        self.set_result("result", body)
        self._redraw_status()
        try:
            self.query_one("#result-scroll", VerticalScroll).scroll_end(animate=False)
        except NoMatches:
            pass

    def _redraw_status(
        self, live: speech.LiveConversation | None = None, *, ended: bool = False
    ) -> None:
        live = live or self._live
        if live is None or not self.is_mounted:
            return
        session = live.session
        parts: list[str] = []
        if ended and session is None:
            # open_session failed; the result pane shows the provider's error.
            parts.append("could not connect")
        elif ended:
            reason = speech.END_REASONS.get(session.end_reason or "", "ended")
            parts.append(f"{reason} after {speech.format_clock(session.duration_seconds)}")
        else:
            state_text = live.status
            if live.status not in ("connecting", "closing", "ended"):
                if live.muted:
                    state_text = "muted"
                elif live.echo_guard and live.playback.is_playing:
                    state_text = "model speaking · mic off"
            parts.append(f"● {state_text}")
            if session is not None:
                limit = (
                    f" / {speech.format_clock(self._limit_seconds)}" if self._limit_seconds else ""
                )
                parts.append(f"{speech.format_clock(session.duration_seconds)}{limit}")
                idle = getattr(session, "seconds_since_user_activity", None)
                limit = self._idle_seconds
                if (
                    limit
                    and isinstance(idle, (int, float))
                    and idle > limit - speech.IDLE_WARNING_SECONDS
                ):
                    left = max(0, int(limit - idle))
                    parts.append(f"[yellow]ends in {left} s without speech[/yellow]")
        # The session keeps the running total; the last usage event is the fallback.
        usage = getattr(session, "usage", None) or live.usage
        if usage is not None:
            parts.append(
                f"speech tokens in {usage.input_speech_tokens:,} out "
                f"{usage.output_speech_tokens:,} · text in {usage.input_text_tokens:,} "
                f"out {usage.output_text_tokens:,}"
            )
            if usage.usd_cost is not None:
                parts.append(f"${usage.usd_cost:.4f}")
        try:
            self.query_one("#s2s-status", Static).update("  ·  ".join(parts))
        except NoMatches:
            pass


def _device_hint(error: BaseException) -> str:
    """A next step for the audio-device errors a first run tends to hit."""
    text = f"{type(error).__name__} {error}".lower()
    if "portaudio" in text or "sounddevice" in text:
        return (
            "\n[yellow]The mic and speakers go through PortAudio. On Linux install "
            "libportaudio2; on macOS give your terminal microphone access in System "
            "Settings > Privacy & Security > Microphone.[/yellow]"
        )
    return ""
