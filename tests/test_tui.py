"""Textual UI tests driven by the Pilot harness. All offline — no provider calls.

These cover mounting, navigation, readiness gating, and modal round-trips. The
real provider-call path is exercised by the shared worker helper but is not hit
here; readiness gating short-circuits before any network call.
"""

import os

import pytest

pytest.importorskip("ai_api_unified")

from textual.widgets import DataTable, Input, Static  # noqa: E402

from sample_ai_api_unified.tui.app import SCREENS, SampleApp  # noqa: E402
from sample_ai_api_unified.tui.modals import ChoiceModal, OnboardingModal  # noqa: E402

# offline_env is provided by tests/conftest.py.


async def test_default_screen_is_completions(offline_env):
    async with SampleApp().run_test() as pilot:
        assert pilot.app.query("CompletionsScreen")


async def test_keybindings_navigate(offline_env):
    async with SampleApp().run_test() as pilot:
        await pilot.press("e")
        await pilot.pause()
        assert pilot.app.query("EmbeddingsScreen")
        await pilot.press("p")
        await pilot.pause()
        assert pilot.app.query("ProvidersScreen")
        await pilot.press("c")
        await pilot.pause()
        assert pilot.app.query("CompletionsScreen")


@pytest.mark.parametrize(
    "key,screen_cls",
    [
        ("completions", "CompletionsScreen"),
        ("conversation", "ConversationScreen"),
        ("structured", "StructuredScreen"),
        ("embeddings", "EmbeddingsScreen"),
        ("images", "ImagesScreen"),
        ("videos", "VideosScreen"),
        ("voice", "VoiceScreen"),
        ("speech_to_speech", "SpeechToSpeechScreen"),
        ("classification", "ClassificationScreen"),
        ("middleware", "MiddlewareScreen"),
        ("observability", "ObservabilityScreen"),
        ("providers", "ProvidersScreen"),
    ],
)
async def test_every_capability_has_a_real_screen(offline_env, key, screen_cls):
    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen(key)
        await pilot.pause()
        assert pilot.app.query(screen_cls)


async def test_structured_gating(offline_env, monkeypatch):
    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen("structured")
        await pilot.pause()
        monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        screen = pilot.app.query_one("StructuredScreen")
        await pilot.click("#contact")
        await pilot.pause()
        assert "no OpenAI credentials (OPENAI_API_KEY)" in str(
            screen.query_one("#result", Static).renderable
        )


async def test_video_generate_prompts_for_confirmation(offline_env, monkeypatch):
    monkeypatch.setenv("VIDEO_ENGINE", "google-gemini")  # provider already configured
    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen("videos")
        await pilot.pause()
        screen = pilot.app.query_one("VideosScreen")
        screen.query_one("#prompt", Input).value = "a neon train at dusk"
        await pilot.click("#generate")
        await pilot.pause()
        assert pilot.app.query("ConfirmModal")  # cost confirmation before any call


def _configured_service_account(monkeypatch, tmp_path):
    """A service-account Google setup: auth mode plus an existing creds file."""
    creds = tmp_path / "sa.json"
    creds.write_text("{}")
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(creds))


async def test_video_google_service_account_without_key_warns(offline_env, monkeypatch, tmp_path):
    # Google video download needs the Files API (api-key auth); on a service
    # account with no Gemini key there is nothing to switch to, so it warns and
    # does not reach the cost confirmation.
    monkeypatch.setenv("VIDEO_ENGINE", "google-gemini")
    _configured_service_account(monkeypatch, tmp_path)
    monkeypatch.delenv("GOOGLE_GEMINI_API_KEY", raising=False)
    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen("videos")
        await pilot.pause()
        screen = pilot.app.query_one("VideosScreen")
        screen.query_one("#prompt", Input).value = "a neon train at dusk"
        await pilot.click("#generate")
        await pilot.pause()
        assert not pilot.app.query("ConfirmModal")  # never reaches the cost prompt
        assert "Files API" in str(screen.query_one("#result", Static).renderable)


async def test_video_google_service_account_with_key_proceeds(offline_env, monkeypatch, tmp_path):
    # Service account plus a Gemini key: it proceeds to the cost confirmation
    # (the call will run under a temporary api_key override).
    monkeypatch.setenv("VIDEO_ENGINE", "google-gemini")
    _configured_service_account(monkeypatch, tmp_path)
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "test-key")
    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen("videos")
        await pilot.pause()
        screen = pilot.app.query_one("VideosScreen")
        screen.query_one("#prompt", Input).value = "a neon train at dusk"
        await pilot.click("#generate")
        await pilot.pause()
        assert pilot.app.query("ConfirmModal")


async def test_middleware_edit_persists_immediately(offline_env, monkeypatch, tmp_path):
    """Toggling a form control writes the profile without a separate Save step."""
    from sample_ai_api_unified import middleware_profile as mp

    yaml_path = tmp_path / "middleware.yaml"
    monkeypatch.setattr(mp.paths, "MIDDLEWARE_YAML_PATH", yaml_path)
    monkeypatch.setattr(mp.envfile, "set_env_values", lambda values: None)

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("middleware")
        await pilot.pause()
        await pilot.pause()  # let call_after_refresh enable autosave
        screen = pilot.app.query_one("MiddlewareScreen")
        from textual.widgets import Switch

        assert screen._autosave is True
        screen.query_one("#pii-enabled", Switch).value = True
        await pilot.pause()
        assert yaml_path.exists()
        assert mp.read_profile(yaml_path).pii.enabled is True


async def test_middleware_disable_pii_persists(offline_env, monkeypatch, tmp_path):
    """Disabling PII redaction takes effect immediately (regression: the switch
    used to persist only on a Save click, so a disabled switch was ignored)."""
    from sample_ai_api_unified import middleware_profile as mp

    yaml_path = tmp_path / "middleware.yaml"
    monkeypatch.setattr(mp.paths, "MIDDLEWARE_YAML_PATH", yaml_path)
    monkeypatch.setattr(mp.envfile, "set_env_values", lambda values: None)
    mp.write_profile(mp.MiddlewareProfile(pii=mp.PiiProfile(enabled=True)), yaml_path)

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("middleware")
        await pilot.pause()
        await pilot.pause()
        screen = pilot.app.query_one("MiddlewareScreen")
        from textual.widgets import Switch

        screen.query_one("#pii-enabled", Switch).value = False
        await pilot.pause()
        assert mp.read_profile(yaml_path).pii.enabled is False


async def test_middleware_mount_does_not_rewrite(offline_env, monkeypatch, tmp_path):
    """Widgets fire Changed events while mounting; those must not autosave and
    clobber the on-disk profile before the user edits anything."""
    from sample_ai_api_unified import middleware_profile as mp

    yaml_path = tmp_path / "middleware.yaml"
    monkeypatch.setattr(mp.paths, "MIDDLEWARE_YAML_PATH", yaml_path)
    monkeypatch.setattr(mp.envfile, "set_env_values", lambda values: None)
    original = mp.MiddlewareProfile(pii=mp.PiiProfile(enabled=True, redact_entities=("EMAIL",)))
    mp.write_profile(original, yaml_path)
    mtime = yaml_path.stat().st_mtime_ns

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("middleware")
        await pilot.pause()
        await pilot.pause()
        # No edit made — the file must be byte-for-byte untouched.
        assert yaml_path.stat().st_mtime_ns == mtime
        assert mp.read_profile(yaml_path).pii.enabled is True


async def test_middleware_edit_preserves_unshown_fields(offline_env, monkeypatch, tmp_path):
    """Auto-applying an edit must not reset fields the form does not expose."""
    from sample_ai_api_unified import middleware_profile as mp

    yaml_path = tmp_path / "middleware.yaml"
    monkeypatch.setattr(mp.paths, "MIDDLEWARE_YAML_PATH", yaml_path)
    monkeypatch.setattr(mp.envfile, "set_env_values", lambda values: None)
    # A profile with a non-default field the form never shows.
    mp.write_profile(mp.MiddlewareProfile(pii=mp.PiiProfile(redact_entities=("EMAIL",))), yaml_path)

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("middleware")
        await pilot.pause()
        await pilot.pause()
        screen = pilot.app.query_one("MiddlewareScreen")
        from textual.widgets import Switch

        screen.query_one("#pii-strict", Switch).value = True  # trigger an autosave
        await pilot.pause()
        assert mp.read_profile(yaml_path).pii.redact_entities == ("EMAIL",)


@pytest.mark.parametrize("key", list(SCREENS))
async def test_result_region_and_collapsed_obs_on_every_screen(offline_env, key):
    from textual.widgets import Collapsible

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen(key)
        await pilot.pause()
        screen = pilot.app.query_one(SCREENS[key])
        # The base owns a single scrollable result region below the controls.
        assert screen.query_one("#result", Static) is not None
        # Observability lives in a Collapsible that starts collapsed.
        obs_panel = screen.query_one("#obs-panel", Collapsible)
        assert obs_panel.collapsed is True


async def test_obs_toggle_binding_expands_and_collapses(offline_env):
    from textual.widgets import Collapsible

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        panel = pilot.app.query_one("#obs-panel", Collapsible)
        assert panel.collapsed is True
        await pilot.press("o")
        await pilot.pause()
        assert pilot.app.query_one("#obs-panel", Collapsible).collapsed is False
        await pilot.press("o")
        await pilot.pause()
        assert pilot.app.query_one("#obs-panel", Collapsible).collapsed is True


async def test_obs_pane_visible_when_expanded_on_short_terminal(offline_env):
    """Regression: on a short terminal the completions controls fill the screen,
    so before the scrolling-column layout the expanded obs pane rendered below
    the fold and looked blank. Expanding must scroll it fully into view."""
    from sample_ai_api_unified.tui.widgets.obs_log import ObservabilityLog

    async with SampleApp().run_test(size=(100, 24)) as pilot:
        pilot.app.show_screen("completions")
        await pilot.pause()
        screen = pilot.app.query_one("CompletionsScreen")
        screen.set_result("result", "\n".join(f"line {i}" for i in range(40)))
        log = pilot.app.query_one(ObservabilityLog)
        for i in range(30):
            log.write(f"event #{i}")
        await pilot.pause()
        # Expand + scroll into view the way the 'o' binding now does.
        pilot.app.action_toggle_obs()
        await pilot.pause()
        await pilot.pause()
        region = log.region
        screen_height = 24
        assert region.height > 0
        assert region.y >= 0
        # The whole log sits within the viewport, not clipped off the bottom.
        assert region.y + region.height <= screen_height


async def test_generate_prompt_reveals_obs_pane(offline_env, monkeypatch):
    """Generating a prompt is a completions call that emits observability events,
    so it must reveal the (collapsed-by-default) pane to surface them."""
    from textual.widgets import Collapsible

    from sample_ai_api_unified import promptgen

    monkeypatch.setattr(promptgen, "generate_prompt", lambda kind: f"generated for {kind}")

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("completions")
        await pilot.pause()
        assert pilot.app.query_one("#obs-panel", Collapsible).collapsed is True
        await pilot.click("#generate")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert pilot.app.query_one("#obs-panel", Collapsible).collapsed is False


async def test_set_result_updates_result_region(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen.set_result("result", "a long response body")
        await pilot.pause()
        assert "a long response body" in str(screen.query_one("#result", Static).renderable)


async def test_obs_demo_expands_the_pane(offline_env, monkeypatch, tmp_path):
    """The observability demo captures events into the pane, so it must expand
    the collapsed-by-default pane to make them visible."""
    import ai_api_unified

    from sample_ai_api_unified import middleware_profile as mp

    yaml_path = tmp_path / "middleware.yaml"
    monkeypatch.setattr(mp.paths, "MIDDLEWARE_YAML_PATH", yaml_path)
    monkeypatch.setattr(mp.envfile, "set_env_values", lambda values: None)

    class _FakeCompletions:
        def send_prompt(self, prompt: str) -> str:
            return "observed"

    monkeypatch.setattr(
        ai_api_unified.AIFactory,
        "get_ai_completions_client",
        staticmethod(lambda: _FakeCompletions()),
    )

    from textual.widgets import Collapsible

    from sample_ai_api_unified import obs

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        obs._RECORDS.append({"event": "ai_api_call_cost", "usd_cost": "0.01"})
        pilot.app.show_screen("middleware")
        await pilot.pause()
        assert pilot.app.query_one("#obs-panel", Collapsible).collapsed is True
        await pilot.click("#obs-demo")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert pilot.app.query_one("#obs-panel", Collapsible).collapsed is False
        # The demo counts its own events and leaves the session's records,
        # which the Observability screen totals, in place.
        assert {"event": "ai_api_call_cost", "usd_cost": "0.01"} in obs.records()


async def test_copy_result_copies_markup_free_error_text(offline_env, monkeypatch):
    from sample_ai_api_unified import clipboard

    captured = {}
    monkeypatch.setattr(
        clipboard, "copy_to_clipboard", lambda text: captured.update(text=text) or True
    )
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen.set_result("result", "[red]RuntimeError: 404 NOT_FOUND[/red]")
        await pilot.pause()
        # The stored copy text has the Rich markup stripped.
        assert screen._last_result == "RuntimeError: 404 NOT_FOUND"
        await pilot.press("y")
        await pilot.pause()
        # The system clipboard (pbcopy/xclip/…) receives the markup-free text.
        assert captured["text"] == "RuntimeError: 404 NOT_FOUND"


async def test_copy_result_falls_back_to_osc52(offline_env, monkeypatch):
    from sample_ai_api_unified import clipboard

    # No OS clipboard tool available → fall back to the terminal OSC 52 path.
    monkeypatch.setattr(clipboard, "copy_to_clipboard", lambda text: False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen.set_result("result", "boom")
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        assert pilot.app.clipboard == "boom"


async def test_multimodal_warns_service_account_without_key(offline_env, monkeypatch):
    # Service-account auth cannot do media embeddings, and with no Gemini API key
    # there is nothing to temporarily switch to — so it must warn.
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    monkeypatch.delenv("GOOGLE_GEMINI_API_KEY", raising=False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("embeddings")
        await pilot.pause()
        screen = pilot.app.query_one("EmbeddingsScreen")
        await pilot.click("#multimodal")
        await pilot.pause()
        result = str(screen.query_one("#result", Static).renderable)
        assert "API-key auth" in result and "GOOGLE_GEMINI_API_KEY" in result


async def test_multimodal_service_account_with_key_proceeds(offline_env, monkeypatch):
    # Service account plus a Gemini API key: the demo proceeds to the image
    # picker (it will run under a temporary api_key override), no warning.
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "test-key")
    async with SampleApp().run_test(size=(140, 44)) as pilot:
        pilot.app.show_screen("embeddings")
        await pilot.pause()
        screen = pilot.app.query_one("EmbeddingsScreen")
        await pilot.click("#multimodal")
        await pilot.pause()
        assert "API-key auth" not in str(screen.query_one("#result", Static).renderable)
        assert pilot.app.query("ChoiceModal")  # advanced to picking an image


def test_temp_env_restores_previous_value(monkeypatch):
    from sample_ai_api_unified import state

    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    with state.temp_env(GOOGLE_AUTH_METHOD="api_key"):
        assert os.environ["GOOGLE_AUTH_METHOD"] == "api_key"
    assert os.environ["GOOGLE_AUTH_METHOD"] == "service_account"


def test_temp_env_restores_absent_key(monkeypatch):
    from sample_ai_api_unified import state

    monkeypatch.delenv("EMBEDDING_MODEL_NAME", raising=False)
    with state.temp_env(EMBEDDING_MODEL_NAME="gemini-embedding-2"):
        assert os.environ["EMBEDDING_MODEL_NAME"] == "gemini-embedding-2"
    assert "EMBEDDING_MODEL_NAME" not in os.environ


def test_temp_env_restores_on_exception(monkeypatch):
    from sample_ai_api_unified import state

    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    with pytest.raises(RuntimeError):
        with state.temp_env(GOOGLE_AUTH_METHOD="api_key"):
            raise RuntimeError("boom")
    assert os.environ["GOOGLE_AUTH_METHOD"] == "service_account"  # restored on error


async def test_videos_display_resolves_stale_model_without_writing(offline_env, monkeypatch):
    """Mounting the Videos screen shows the model the next call will use (a stale
    Vertex-only name resolves to the Developer-API default) but must not persist
    on a mount."""
    from sample_ai_api_unified import state

    monkeypatch.setenv("VIDEO_ENGINE", "google-gemini")
    monkeypatch.setenv("VIDEO_MODEL_NAME", "veo-3.0-fast-generate-001")  # Vertex-only, 404s
    writes: list = []
    monkeypatch.setattr(state, "set_model", lambda cap, model: writes.append((cap, model)))

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("videos")
        await pilot.pause()
        line = str(pilot.app.query_one("VideosScreen").query_one(".engine-line", Static).renderable)
        assert "veo-3.1-lite-generate-preview" in line  # the resolved Developer-API default
        assert writes == []  # a mere mount persisted nothing


async def test_related_rank_needs_a_seed(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("embeddings")
        await pilot.pause()
        screen = pilot.app.query_one("EmbeddingsScreen")
        await pilot.click("#related")
        await pilot.pause()
        assert "Enter a phrase" in str(screen.query_one("#result", Static).renderable)


async def test_related_rank_gates_on_completions(offline_env, monkeypatch):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("embeddings")
        await pilot.pause()
        screen = pilot.app.query_one("EmbeddingsScreen")
        screen.query_one("#text", Input).value = "dogs like to sniff things"
        monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")  # generation unavailable
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        await pilot.click("#related")
        await pilot.pause()
        assert "no OpenAI credentials (OPENAI_API_KEY)" in str(
            screen.query_one("#result", Static).renderable
        )


async def test_readiness_gating(offline_env, monkeypatch):
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        assert screen.require_ready() is True

        monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert screen.require_ready() is False


async def test_readiness_picks_the_first_engine_with_credentials(offline_env, monkeypatch):
    from sample_ai_api_unified import state

    picked = {}
    monkeypatch.setattr(
        state, "set_engine", lambda capability, selector: picked.update({capability: selector})
    )
    monkeypatch.delenv("COMPLETIONS_ENGINE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    async with SampleApp().run_test() as pilot:
        notices = []
        monkeypatch.setattr(pilot.app, "notify", lambda message, **kw: notices.append(message))
        pilot.app.query_one("CompletionsScreen").require_ready()
    assert picked == {"completions": "google-gemini"}
    assert notices[0] == "Completions engine set to google-gemini."


async def test_completions_empty_prompt_warns(offline_env):
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._send("")
        await pilot.pause()
        assert "Enter a prompt" in str(screen.query_one("#result", Static).renderable)


async def test_completions_unconfigured_engine_warns(offline_env, monkeypatch):
    async with SampleApp().run_test() as pilot:
        monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        screen = pilot.app.query_one("CompletionsScreen")
        screen._send("hello")
        await pilot.pause()
        assert "no OpenAI credentials (OPENAI_API_KEY)" in str(
            screen.query_one("#result", Static).renderable
        )


async def test_completions_stream_renders_chunks_live(offline_env, monkeypatch):
    import ai_api_unified

    from sample_ai_api_unified import middleware_profile as mp

    # PII disabled so streaming is allowed.
    monkeypatch.setattr(mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile())

    class _FakeStreamingClient:
        # A chunk with Rich-markup-like brackets ([/INST]) must render literally,
        # not abort the stream with a MarkupError.
        def send_prompt_streaming(self, prompt, *, other_params=None):
            return iter(["Use the ", "[/INST] ", "token."])

    monkeypatch.setattr(
        ai_api_unified.AIFactory,
        "get_ai_completions_client",
        staticmethod(lambda: _FakeStreamingClient()),
    )

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._stream("what does [/INST] mean?")  # bracketed prompt echo too
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        # _last_result is the markup-resolved plain text (what the user sees and
        # can copy); the brackets survive because the text was escaped.
        result = screen._last_result
        assert "Use the [/INST] token." in result  # chunks accumulated, brackets intact
        assert "what does [/INST] mean?" in result  # prompt echo intact
        assert "streamed 3 chunks" in result  # completion summary


async def test_completions_stream_button_is_wired(offline_env, monkeypatch):
    """Clicking Stream reaches the handler (guards the @on wiring)."""
    import ai_api_unified

    from sample_ai_api_unified import middleware_profile as mp

    monkeypatch.setattr(mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile())

    class _FakeStreamingClient:
        def send_prompt_streaming(self, prompt, *, other_params=None):
            return iter(["ok"])

    monkeypatch.setattr(
        ai_api_unified.AIFactory,
        "get_ai_completions_client",
        staticmethod(lambda: _FakeStreamingClient()),
    )
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        await pilot.pause()  # let the layout settle so the click hit-tests
        screen = pilot.app.query_one("CompletionsScreen")
        screen.query_one("#prompt", Input).value = "hi"
        await pilot.click("#stream")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "streamed 1 chunks" in str(screen.query_one("#result", Static).renderable)


async def test_completions_stream_blocked_when_pii_enabled(offline_env, monkeypatch):
    from sample_ai_api_unified import middleware_profile as mp

    monkeypatch.setattr(
        mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile(pii=mp.PiiProfile(enabled=True))
    )
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._stream("hi")
        await pilot.pause()
        result = str(screen.query_one("#result", Static).renderable)
        assert "PII redaction" in result and "Middleware screen" in result


async def test_completions_stream_empty_prompt_warns(offline_env):
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._stream("")
        await pilot.pause()
        assert "Enter a prompt" in str(screen.query_one("#result", Static).renderable)


async def test_completions_stream_error_is_shown_not_fatal(offline_env, monkeypatch):
    import ai_api_unified

    from sample_ai_api_unified import middleware_profile as mp

    monkeypatch.setattr(mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile())

    class _BoomClient:
        def send_prompt_streaming(self, prompt, *, other_params=None):
            def gen():
                yield "partial "
                raise RuntimeError("stream broke")

            return gen()

    monkeypatch.setattr(
        ai_api_unified.AIFactory,
        "get_ai_completions_client",
        staticmethod(lambda: _BoomClient()),
    )
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._stream("hi")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        result = str(screen.query_one("#result", Static).renderable)
        assert "RuntimeError" in result and "stream broke" in result
        assert pilot.app.query("CompletionsScreen")  # app still alive


import ai_api_unified as _aiu  # noqa: E402

# Batch completions need ai-api-unified 2.13.0+; CI installs the base library
# from PyPI (2.11.0), so skip these there. They run against a local checkout.
requires_batch = pytest.mark.skipif(
    not hasattr(_aiu, "AIBatchRequestItem"),
    reason="batch API requires ai-api-unified 2.13.0+",
)


@requires_batch
async def test_batch_gated_on_capability(offline_env, monkeypatch):
    import ai_api_unified

    class _NoBatch:
        model_name = "gpt-4o-mini"

        class capabilities:  # noqa: N801 - mirrors the client attribute
            supports_batch = False

    monkeypatch.setattr(
        ai_api_unified.AIFactory, "get_ai_completions_client", staticmethod(lambda: _NoBatch())
    )
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._on_batch()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "does not support batch" in screen._last_result


@requires_batch
async def test_batch_submits_polls_and_renders_results(offline_env, monkeypatch):
    import ai_api_unified
    from ai_api_unified import (
        AIBatchItemStatus,
        AIBatchJob,
        AIBatchResultItem,
        AIBatchStatus,
    )

    from sample_ai_api_unified.tui.screens import completions as comp

    monkeypatch.setattr(comp, "BATCH_POLL_SECONDS", 0)  # don't sleep in the test

    class _Batch:
        model_name = "claude-opus-4-8"

        class capabilities:  # noqa: N801
            supports_batch = True

        def __init__(self):
            self._items = []
            self._polls = 0

        def submit_batch(self, items):
            self._items = items
            return AIBatchJob(
                batch_id="claude:b1",
                provider_batch_id="b1",
                status=AIBatchStatus.IN_PROGRESS,
                request_count=len(items),
                processing_count=len(items),
            )

        def get_batch(self, job):  # ends on the first poll
            self._polls += 1
            return job.model_copy(
                update={
                    "status": AIBatchStatus.ENDED,
                    "processing_count": 0,
                    "succeeded_count": len(self._items),
                }
            )

        def get_batch_results(self, job):
            return [
                AIBatchResultItem(
                    custom_id=item.custom_id,
                    status=AIBatchItemStatus.SUCCEEDED,
                    text=f"answer for {item.custom_id}",
                    provider_prompt_tokens=8,
                    provider_completion_tokens=4,
                )
                for item in self._items
            ]

    monkeypatch.setattr(
        ai_api_unified.AIFactory, "get_ai_completions_client", staticmethod(lambda: _Batch())
    )
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._on_batch()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        result = screen._last_result
        assert "q1" in result and "answer for q1" in result  # correlated by custom_id
        assert "succeeded" in result and "claude:b1" in result


async def test_completions_send_renders_bracketed_reply(offline_env, monkeypatch):
    """A non-streaming reply with bracket tokens must render literally, not crash."""
    import ai_api_unified

    class _FakeClient:
        def send_prompt(self, prompt, *, other_params=None):
            return "code: [/foo] and [bold]x"

    monkeypatch.setattr(
        ai_api_unified.AIFactory,
        "get_ai_completions_client",
        staticmethod(lambda: _FakeClient()),
    )
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._send("hi [/x]")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "[/foo]" in screen._last_result and "[bold]x" in screen._last_result
        assert pilot.app.query("CompletionsScreen")  # rendered without aborting


# The params classes import provider SDK modules that live behind optional
# extras; CI installs the base library only, so skip engines whose SDK is
# absent (same convention as test_catalog_registry_sync).
@pytest.mark.parametrize(
    "engine,sdk_module",
    [
        ("openai", "openai"),
        ("google-gemini", "google.genai"),
        ("claude", None),  # base params only — no provider SDK import
    ],
)
def test_prompt_params_cover_each_native_engine(engine, sdk_module):
    """System-prompt/image params exist for every engine whose library client
    honors them."""
    from sample_ai_api_unified.tui.screens.completions import _prompt_params

    if sdk_module is not None:
        pytest.importorskip(sdk_module)
    params = _prompt_params(engine, system_prompt="be terse")
    assert params is not None, f"{engine} should support system prompts"
    assert params.system_prompt == "be terse"


def test_prompt_params_unknown_engine_falls_back_to_none():
    from sample_ai_api_unified.tui.screens.completions import _prompt_params

    assert _prompt_params("some-custom-engine", system_prompt="x") is None


async def test_count_tokens_gates_on_capability(offline_env, monkeypatch):
    """Non-supporting providers get a message; supporting ones get a count."""
    import ai_api_unified

    class _NoCount:
        model_name = "gpt-4o-mini"

        class capabilities:  # noqa: N801 - mimics the client attribute
            supports_token_counting = False

    monkeypatch.setattr(
        ai_api_unified.AIFactory, "get_ai_completions_client", staticmethod(lambda: _NoCount())
    )
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen.query_one("#prompt", Input).value = "measure me"
        screen._on_count()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "does not support provider-side token counting" in screen._last_result

    class _Counts:
        model_name = "amazon.nova-lite-v1:0"

        class capabilities:  # noqa: N801
            supports_token_counting = True

        def count_tokens(self, prompt, *, other_params=None):
            return 42

    monkeypatch.setattr(
        ai_api_unified.AIFactory, "get_ai_completions_client", staticmethod(lambda: _Counts())
    )
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen.query_one("#prompt", Input).value = "measure me"
        screen._on_count()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "42" in screen._last_result and "input tokens" in screen._last_result


async def test_model_info_shows_structured_pricing_and_lifecycle(offline_env, monkeypatch):
    """Model info renders the 2.9.0 split rates, example cost, and lifecycle."""
    import ai_api_unified

    class _Client:
        model_name = "gpt-5.6-luna"
        max_context_tokens = 128_000

        @property
        def capabilities(self):
            from ai_api_unified.pricing import get_model_pricing

            class Caps:
                pricing = get_model_pricing("openai", "gpt-5.6-luna")

            return Caps()

        def compute_completion_cost(self, *, input_tokens, output_tokens=0, cached_input_tokens=0):
            return 0.00045

    monkeypatch.setattr(
        ai_api_unified.AIFactory, "get_ai_completions_client", staticmethod(lambda: _Client())
    )
    monkeypatch.setattr(
        ai_api_unified.AIFactory, "list_completion_models", staticmethod(lambda c: ["gpt-5.6-luna"])
    )
    monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")
        screen._on_info()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        result = screen._last_result
        assert "per 1M tokens" in result and "input $" in result  # split rates
        assert "compute_completion_cost" in result  # example cost line
        assert "Lifecycle: active" in result  # registry lifecycle status


async def test_middleware_emit_cost_switch_persists(offline_env, monkeypatch, tmp_path):
    from sample_ai_api_unified import middleware_profile as mp

    yaml_path = tmp_path / "middleware.yaml"
    monkeypatch.setattr(mp.paths, "MIDDLEWARE_YAML_PATH", yaml_path)
    monkeypatch.setattr(mp.envfile, "set_env_values", lambda values: None)

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("middleware")
        await pilot.pause()
        await pilot.pause()  # let autosave arm
        screen = pilot.app.query_one("MiddlewareScreen")
        from textual.widgets import Select, Switch

        # The new switch must not push other controls off a 120-col terminal:
        # the log-level Select stays fully inside the viewport.
        log_level = screen.query_one("#obs-log-level", Select)
        assert log_level.region.right <= pilot.app.size.width
        screen.query_one("#obs-emit-cost", Switch).value = True
        await pilot.pause()
        assert mp.read_profile(yaml_path).observability.emit_cost is True


async def test_providers_tables_populate(offline_env):
    from sample_ai_api_unified import catalog

    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen("providers")
        await pilot.pause()
        config = pilot.app.query_one("#config-table", DataTable)
        status = pilot.app.query_one("#status-table", DataTable)
        assert config.row_count == len(catalog.CAPABILITIES)
        # One status row per provider in the catalog (openai, anthropic,
        # google, aws, azure, elevenlabs, ...) — derive, don't hardcode.
        assert status.row_count == len(catalog.PROVIDERS)


async def test_choice_modal_returns_selection(offline_env):
    async with SampleApp().run_test() as pilot:
        captured = {}
        pilot.app.push_screen(
            ChoiceModal("pick", [("Alpha", "a"), ("Beta", "b")]),
            lambda value: captured.setdefault("value", value),
        )
        await pilot.pause()
        await pilot.press("enter")  # highlighted first item
        await pilot.pause()
        assert captured["value"] == "a"


async def test_worker_error_is_reported_not_fatal(offline_env):
    """A failing provider call shows the error and keeps the app alive.

    Regression: the thread worker must use exit_on_error=False, otherwise any
    provider exception tears the whole TUI down.
    """
    async with SampleApp().run_test() as pilot:
        screen = pilot.app.query_one("CompletionsScreen")

        def boom():
            raise RuntimeError("provider exploded")

        screen.run_blocking(boom, on_success=lambda _v: None, description="failing")
        text = ""
        for _ in range(50):
            await pilot.pause(0.05)
            text = str(screen.query_one("#result", Static).renderable)
            if "provider exploded" in text:
                break
        assert pilot.app.is_running  # app did not exit
        assert "RuntimeError" in text and "provider exploded" in text


@pytest.mark.parametrize(
    "key,screen_cls,input_id,expected_kind",
    [
        ("completions", "CompletionsScreen", "#prompt", "completion"),
        ("images", "ImagesScreen", "#prompt", "image"),
        ("videos", "VideosScreen", "#prompt", "video"),
        ("voice", "VoiceScreen", "#text", "tts"),
    ],
)
async def test_generate_prompt_fills_input(
    offline_env, monkeypatch, key, screen_cls, input_id, expected_kind
):
    """The 'Generate prompt' button fills the input via the (stubbed) API."""
    from sample_ai_api_unified import promptgen

    seen = {}

    def fake_generate(kind: str) -> str:
        seen["kind"] = kind
        return f"generated for {kind}"

    monkeypatch.setattr(promptgen, "generate_prompt", fake_generate)
    monkeypatch.setenv("IMAGE_ENGINE", "google-gemini")
    monkeypatch.setenv("VIDEO_ENGINE", "google-gemini")
    monkeypatch.setenv("AI_VOICE_ENGINE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "x")

    async with SampleApp().run_test(size=(140, 44)) as pilot:
        pilot.app.show_screen(key)
        await pilot.pause()
        screen = pilot.app.query_one(screen_cls)
        await pilot.click("#gen-prompt" if key != "completions" else "#generate")
        for _ in range(40):
            await pilot.pause(0.05)
            if screen.query_one(input_id, Input).value:
                break
        assert seen["kind"] == expected_kind
        assert screen.query_one(input_id, Input).value == f"generated for {expected_kind}"


async def test_multimodal_no_silent_engine_switch(offline_env, monkeypatch):
    """Clicking Multimodal without google configured must not rewrite .env."""
    from sample_ai_api_unified.tui.screens import embeddings as emb

    monkeypatch.delenv("GOOGLE_GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    monkeypatch.setenv("EMBEDDING_ENGINE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    called = {}
    monkeypatch.setattr(
        emb.state, "set_engine", lambda *a, **k: called.setdefault("switched", True)
    )

    async with SampleApp().run_test(size=(140, 44)) as pilot:
        pilot.app.show_screen("embeddings")
        await pilot.pause()
        screen = pilot.app.query_one("EmbeddingsScreen")
        await pilot.click("#multimodal")
        await pilot.pause()
        assert "google-gemini configured" in str(screen.query_one("#result", Static).renderable)
        assert "switched" not in called  # engine was not changed


async def test_generate_prompt_needs_completions(offline_env, monkeypatch):
    """Generation gates on the completions engine, not the screen's own engine."""
    monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("images")
        await pilot.pause()
        screen = pilot.app.query_one("ImagesScreen")
        await pilot.click("#gen-prompt")
        await pilot.pause()
        assert "no OpenAI credentials (OPENAI_API_KEY)" in str(
            screen.query_one("#result", Static).renderable
        )


async def test_structured_shows_full_prompt(offline_env, monkeypatch):
    """The structured screen must surface the exact strict_schema_prompt text."""

    captured = {}

    class FakeResult:
        def model_dump(self, exclude=None):
            return {"name": "Ada"}

    class FakeClient:
        def strict_schema_prompt(self, *, prompt, response_model, max_response_tokens):
            captured["prompt"] = prompt
            return FakeResult()

    import ai_api_unified

    monkeypatch.setattr(
        ai_api_unified.AIFactory, "get_ai_completions_client", staticmethod(lambda: FakeClient())
    )

    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen("structured")
        await pilot.pause()
        screen = pilot.app.query_one("StructuredScreen")
        await pilot.click("#contact")
        rendered = ""
        for _ in range(40):
            await pilot.pause(0.05)
            rendered = str(screen.query_one("#result", Static).renderable)
            if "Prompt:" in rendered:
                break
        # the exact prompt sent is shown, and it is the schema's get_prompt()
        assert "Prompt:" in rendered
        assert captured["prompt"] in rendered
        assert "Extract the person's name" in rendered


async def test_onboarding_modal_saves_keys(offline_env, monkeypatch):
    from sample_ai_api_unified import catalog

    saved = {}
    monkeypatch.setattr(
        "sample_ai_api_unified.tui.modals.onboarding.envfile.set_env_values", saved.update
    )
    monkeypatch.setattr(
        "sample_ai_api_unified.tui.modals.onboarding.envfile.reload_env", lambda: None
    )
    monkeypatch.setenv("ELEVEN_LABS_API_KEY", "")

    async with SampleApp().run_test() as pilot:
        captured = {}
        pilot.app.push_screen(
            OnboardingModal(catalog.PROVIDERS["elevenlabs"]),
            lambda ready: captured.setdefault("ready", ready),
        )
        await pilot.pause()
        pilot.app.query_one("#key-ELEVEN_LABS_API_KEY", Input).value = "sk-fake"
        await pilot.click("#save")
        await pilot.pause()
        assert saved == {"ELEVEN_LABS_API_KEY": "sk-fake"}


async def test_gateway_onboarding_prefills_local_url_and_shows_note(offline_env, monkeypatch):
    from textual.widgets import Label

    from sample_ai_api_unified import catalog
    from sample_ai_api_unified.tui.modals import OnboardingModal

    saved = {}
    monkeypatch.setattr(
        "sample_ai_api_unified.tui.modals.onboarding.envfile.set_env_values", saved.update
    )
    monkeypatch.setattr(
        "sample_ai_api_unified.tui.modals.onboarding.envfile.reload_env", lambda: None
    )

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.push_screen(OnboardingModal(catalog.PROVIDERS["gateway"]))
        await pilot.pause()
        url = pilot.app.screen.query_one("#key-OPENAI_COMPATIBLE_BASE_URL", Input)
        assert url.value == catalog.GATEWAY_LOCAL_BASE_URL
        assert pilot.app.screen.query_one("#key-OPENAI_COMPATIBLE_API_KEY", Input).value == ""
        note = str(pilot.app.screen.query_one("#dialog-note", Label).renderable)
        assert "make serve" in note and "local-dev-key" in note
        pilot.app.screen.query_one("#key-OPENAI_COMPATIBLE_API_KEY", Input).value = "local-dev-key"
        await pilot.click("#save")
        await pilot.pause()
    assert saved == {
        "OPENAI_COMPATIBLE_BASE_URL": catalog.GATEWAY_LOCAL_BASE_URL,
        "OPENAI_COMPATIBLE_API_KEY": "local-dev-key",
    }


async def test_readiness_gate_heals_a_retired_model(offline_env, monkeypatch):
    from sample_ai_api_unified import state

    healed = {}
    monkeypatch.setattr(
        state, "set_model", lambda capability, model: healed.update({capability: model})
    )
    monkeypatch.setenv("IMAGE_ENGINE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("IMAGE_MODEL_NAME", "dall-e-3")
    async with SampleApp().run_test() as pilot:
        pilot.app.show_screen("images")
        await pilot.pause()
        notices = []
        monkeypatch.setattr(pilot.app, "notify", lambda message, **kw: notices.append(message))
        assert pilot.app.query_one("ImagesScreen").require_ready() is True
    assert healed == {"images": "gpt-image-2.5-sunburst"}
    assert notices == ["dall-e-3 is retired; switched to gpt-image-2.5-sunburst."]


# ── speech-to-speech ─────────────────────────────────────────────────


def _speech_env(monkeypatch, *, aws_profile: str = "test-profile", openai_key: str = "") -> None:
    # setenv records the original so teardown undoes the screen's own writes.
    monkeypatch.setenv("SPEECH_TO_SPEECH_ENGINE", "")
    monkeypatch.setenv("SPEECH_TO_SPEECH_MODEL_NAME", "")
    monkeypatch.setenv("AWS_PROFILE", aws_profile)
    monkeypatch.setenv("OPENAI_API_KEY", openai_key)
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(key, "")
    # Nova Sonic needs Python 3.12 (test_speech_screen_needs_python_312), and
    # CI runs 3.11. These tests drive the screen past that gate with fakes.
    from sample_ai_api_unified import readiness

    monkeypatch.setattr(readiness, "min_python", lambda capability, selector: None)


async def _wait_for(pilot, predicate, attempts: int = 200) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause(0.01)
    raise AssertionError("timed out")


async def test_speech_screen_runs_a_conversation(offline_env, monkeypatch):
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from types import SimpleNamespace

    from speech_fakes import CHUNK, FakeAudio, FakeClient, FakeSession, event, transcript
    from textual.widgets import Button

    from sample_ai_api_unified import speech
    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch)
    usage = SimpleNamespace(
        input_speech_tokens=120,
        output_speech_tokens=340,
        input_text_tokens=50,
        output_text_tokens=30,
        usd_cost=None,
    )
    session = FakeSession(
        [
            transcript("user", "what time is it"),
            transcript("assistant", "It is noon.", final=True),
            event("usage", usage=usage),
        ]
    )
    client = FakeClient(session)
    client.model = "amazon.nova-2-5-sonic"
    client.capabilities = SimpleNamespace(
        supports_turn_detection_sensitivity=True,
        supports_tool_use=True,
        max_session_seconds=480,
    )
    audio = FakeAudio()
    monkeypatch.setattr(screen_module, "build_client", lambda: client)
    monkeypatch.setattr(
        screen_module.SpeechToSpeechScreen, "audio_factory", staticmethod(lambda: audio)
    )

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        screen.query_one("#start", Button).press()
        await _wait_for(pilot, lambda: audio.on_mic is not None)
        # The first engine with credentials is selected, with its default model.
        assert os.environ["SPEECH_TO_SPEECH_ENGINE"] == "nova-sonic"
        assert os.environ["SPEECH_TO_SPEECH_MODEL_NAME"] == "amazon.nova-2-5-sonic"
        config = client.opened_with
        assert [tool.name for tool in config.tools] == [speech.TIME_TOOL_NAME]
        assert config.voice_id is None and config.turn_detection_sensitivity is None
        assert screen._live.echo_guard is True  # on by default: speakers echo
        assert screen.query_one("#start", Button).disabled
        audio.on_mic(b"\x01\x00" * (CHUNK // 2))
        await _wait_for(pilot, lambda: session.sent and "It is noon." in screen._last_result)
        assert "what time is it" in screen._last_result
        screen.query_one("#stop", Button).press()
        await _wait_for(pilot, lambda: not screen.query_one("#start", Button).disabled)
        status = str(screen.query_one("#s2s-status", Static).renderable)
        assert "stopped after" in status and "speech tokens in 120" in status
        assert session.close_calls >= 1 and audio.closed


async def test_speech_screen_without_aws_credentials_does_not_start(offline_env, monkeypatch):
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from textual.widgets import Button

    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch, aws_profile="")
    built: list[bool] = []
    monkeypatch.setattr(screen_module, "build_client", lambda: built.append(True))

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        screen.query_one("#start", Button).press()
        await pilot.pause()
        assert "nova-sonic: no AWS Bedrock credentials" in screen._last_result
        assert not built
        assert not screen.query_one("#start", Button).disabled


async def test_speech_voice_picker_cancel_restores_the_hint(offline_env, monkeypatch):
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from types import SimpleNamespace

    from textual.widgets import Button

    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch)
    voice = SimpleNamespace(voice_id="tiffany", locale="en-US", gender="female", polyglot=True)
    client = SimpleNamespace(
        model="amazon.nova-2-5-sonic",
        capabilities=SimpleNamespace(default_voice_id="matthew"),
        list_voices=lambda: [voice],
    )
    monkeypatch.setattr(screen_module, "build_voice_client", lambda: client)

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        screen.query_one("#voice", Button).press()
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, ChoiceModal))
        assert "Press Start" in screen._last_result
        pilot.app.screen.dismiss(None)
        await pilot.pause()
        assert screen._voice_id is None and "Press Start" in screen._last_result


async def test_speech_voice_picker_lists_voices_without_aws_credentials(offline_env, monkeypatch):
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from types import SimpleNamespace

    from textual.widgets import Button

    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch, aws_profile="")
    voices = [
        SimpleNamespace(voice_id="matthew", locale="en-US", gender="masculine", polyglot=True),
        SimpleNamespace(
            voice_id="kiara",
            locale="en-IN",
            gender="feminine",
            polyglot=False,
            other_locales=["hi-IN"],
        ),
    ]
    client = SimpleNamespace(
        model="amazon.nova-2-5-sonic",
        capabilities=SimpleNamespace(default_voice_id="matthew"),
        list_voices=lambda: voices,
    )
    built: list[bool] = []
    monkeypatch.setattr(screen_module, "build_client", lambda: built.append(True))
    monkeypatch.setattr(screen_module, "build_voice_client", lambda: client)

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        screen.query_one("#voice", Button).press()
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, ChoiceModal))
        labels = [label for label, _ in pilot.app.screen._options]
        assert labels[0] == "model default (matthew)"
        assert "kiara · en-IN · feminine · also hi-IN" in labels
        assert "matthew · en-US · masculine · speaks every language" in labels
        assert not built
        pilot.app.screen.dismiss("kiara")
        await pilot.pause()
        assert screen._voice_id == "kiara"
        # No engine has credentials, so the first is selected, as Start would.
        assert os.environ["SPEECH_TO_SPEECH_ENGINE"] == "nova-sonic"


def test_voice_client_is_built_with_the_model_check_off(offline_env, monkeypatch):
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from ai_api_unified import AIFactory

    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch)
    monkeypatch.setenv("SPEECH_TO_SPEECH_ENGINE", "nova-sonic")
    monkeypatch.setenv("SPEECH_TO_SPEECH_MODEL_NAME", "amazon.nova-2-sonic-v1:0")
    calls: list[dict] = []
    monkeypatch.setattr(
        AIFactory, "get_ai_speech_to_speech_client", lambda **kwargs: calls.append(kwargs)
    )
    screen_module.build_voice_client()
    assert calls == [
        {
            "model_name": "amazon.nova-2-sonic-v1:0",
            "speech_to_speech_engine": "nova-sonic",
            "config": {"model_check": {"mode": "off"}},
        }
    ]


async def test_speech_status_names_the_end_and_warns_before_idle(offline_env, monkeypatch):
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from types import SimpleNamespace

    from sample_ai_api_unified import speech
    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        live = speech.LiveConversation(None, None, None)
        live.status = "listening"
        live.session = SimpleNamespace(
            usage=None, duration_seconds=260.0, seconds_since_user_activity=250.0
        )
        screen._live = live
        # A model with no idle limit (OpenAI Realtime) gets no warning.
        screen._idle_seconds = None
        screen._redraw_status()
        status = str(screen.query_one("#s2s-status", Static).renderable)
        assert "without speech" not in status
        screen._idle_seconds = 295  # Nova Sonic
        screen._redraw_status()
        status = str(screen.query_one("#s2s-status", Static).renderable)
        assert "ends in 45 s without speech" in status
        live.session.end_reason = "time_limit"
        screen._redraw_status(live, ended=True)
        status = str(screen.query_one("#s2s-status", Static).renderable)
        assert "reached the model's session limit after 4:20" in status
        # A session that never opened (no credits, bad key) does not stay "connecting".
        unopened = speech.LiveConversation(None, None, None)
        screen._redraw_status(unopened, ended=True)
        status = str(screen.query_one("#s2s-status", Static).renderable)
        assert status == "could not connect"
        screen._live = None


async def test_speech_screen_needs_python_312(offline_env, monkeypatch):
    from textual.widgets import Button

    from sample_ai_api_unified import readiness
    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch)
    monkeypatch.setattr(readiness, "min_python", lambda capability, selector: (99, 0))
    built: list[bool] = []
    monkeypatch.setattr(screen_module, "build_client", lambda: built.append(True))

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        screen.query_one("#start", Button).press()
        await pilot.pause()
        assert "nova-sonic needs Python 99.0; this app runs on" in screen._last_result
        assert not built


async def test_speech_screen_starts_openai_realtime_when_only_openai_has_a_key(
    offline_env, monkeypatch
):
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from types import SimpleNamespace

    from speech_fakes import FakeAudio, FakeClient, FakeSession, transcript
    from textual.widgets import Button

    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch, aws_profile="", openai_key="sk-test")
    session = FakeSession([transcript("assistant", "Hello from Realtime.", final=True)])
    client = FakeClient(session)
    client.model = "gpt-realtime-2.1"
    client.capabilities = SimpleNamespace(
        supports_turn_detection_sensitivity=True,
        supports_tool_use=True,
        max_session_seconds=3600,
        idle_timeout_seconds=None,
    )
    audio = FakeAudio()
    monkeypatch.setattr(screen_module, "build_client", lambda: client)
    monkeypatch.setattr(
        screen_module.SpeechToSpeechScreen, "audio_factory", staticmethod(lambda: audio)
    )

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        screen.query_one("#start", Button).press()
        await _wait_for(pilot, lambda: "Hello from Realtime." in screen._last_result)
        # Nova Sonic, first in the catalog, has no credentials here.
        assert os.environ["SPEECH_TO_SPEECH_ENGINE"] == "openai-realtime"
        assert os.environ["SPEECH_TO_SPEECH_MODEL_NAME"] == "gpt-realtime-2.1"
        assert screen._idle_seconds is None and screen._limit_seconds == 3600
        screen.query_one("#stop", Button).press()
        await _wait_for(pilot, lambda: not screen.query_one("#start", Button).disabled)


async def test_speech_engine_picker_switches_engine_and_resets_the_voice(offline_env, monkeypatch):
    from textual.widgets import Button

    from sample_ai_api_unified.tui.screens import speech_to_speech as screen_module

    _speech_env(monkeypatch)
    monkeypatch.setenv("SPEECH_TO_SPEECH_ENGINE", "nova-sonic")
    monkeypatch.setenv("SPEECH_TO_SPEECH_MODEL_NAME", "amazon.nova-2-5-sonic")

    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("speech_to_speech")
        await pilot.pause()
        screen = pilot.app.query_one(screen_module.SpeechToSpeechScreen)
        screen._voice_id = "tiffany"
        screen.query_one("#s2s-status", Static).update("could not connect")
        screen.query_one("#engine", Button).press()
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, ChoiceModal))
        labels = [label for label, _ in pilot.app.screen._options]
        assert labels[0] == "nova-sonic (current) · Amazon Nova Sonic, 8-minute sessions"
        assert labels[1] == "openai-realtime · no OpenAI credentials"
        pilot.app.screen.dismiss("openai-realtime")
        # OpenAI has no key, so the key form opens; cancelling keeps the engine.
        await _wait_for(pilot, lambda: isinstance(pilot.app.screen, OnboardingModal))
        pilot.app.screen.dismiss(False)
        await pilot.pause()
        assert os.environ["SPEECH_TO_SPEECH_ENGINE"] == "openai-realtime"
        assert os.environ["SPEECH_TO_SPEECH_MODEL_NAME"] == "gpt-realtime-2.1"
        assert screen._voice_id is None
        assert "Press Start" in screen._last_result
        line = str(screen.query_one(".engine-line", Static).renderable)
        assert "openai-realtime" in line and "gpt-realtime-2.1" in line
        assert "no OpenAI credentials (OPENAI_API_KEY)" in line
        assert str(screen.query_one("#s2s-status", Static).renderable) == ""


# ── classification ───────────────────────────────────────────────────


def _classify_env(monkeypatch):
    """Fake classifier and describer; only the Google key (from conftest) is set."""
    from classify_fakes import FakeClassifier, FakeDescriber

    from sample_ai_api_unified import classify

    # setenv records the original so teardown undoes the screen's own writes.
    monkeypatch.setenv("CLASSIFIER_ENGINE", "")
    monkeypatch.setenv("CLASSIFIER_MODEL_NAME", "")
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.setenv(key, "")
    client = FakeClassifier()
    built: list[tuple[str, str]] = []

    def build_classifier(engine, model):
        built.append((engine, model))
        return client

    describer = FakeDescriber()
    monkeypatch.setattr(classify, "build_classifier", build_classifier)
    monkeypatch.setattr(classify, "build_describer", lambda: describer)
    classify.clear_description_cache()
    return client, built, describer


def _classification_result(pilot) -> str:
    from sample_ai_api_unified.tui.screens.classification import ClassificationScreen

    return pilot.app.query_one(ClassificationScreen)._last_result


async def test_classification_screen_shows_the_case_before_running(offline_env, monkeypatch):
    _classify_env(monkeypatch)
    async with SampleApp().run_test(size=(140, 50)) as pilot:
        pilot.app.show_screen("classification")
        await _wait_for(pilot, lambda: "Which decade said it?" in _classification_result(pilot))
        text = _classification_result(pilot)
        assert "Options: 1920s, 1960s, 1980s, 2000s, 2020s" in text
        assert "speakeasy" in text


async def test_classification_screen_picks_an_engine_and_classifies(offline_env, monkeypatch):
    client, built, _ = _classify_env(monkeypatch)
    async with SampleApp().run_test(size=(140, 50)) as pilot:
        pilot.app.show_screen("classification")
        await pilot.pause()
        await pilot.click("#classify")
        await _wait_for(pilot, lambda: "answered" in _classification_result(pilot))
        text = _classification_result(pilot)
    assert built == [("google-gemini-decisions", "gemini-decision-1")]
    assert os.environ["CLASSIFIER_ENGINE"] == "google-gemini-decisions"
    assert "1920s" in text and "90%" in text
    assert len(client.calls) == 6


async def test_classification_screen_classifies_typed_text(offline_env, monkeypatch):
    client, _, _ = _classify_env(monkeypatch)
    async with SampleApp().run_test(size=(140, 50)) as pilot:
        pilot.app.show_screen("classification")
        await pilot.pause()
        pilot.app.query_one("#own-text", Input).value = "Totally tubular, dude."
        await pilot.click("#classify")
        await _wait_for(pilot, lambda: "answered" in _classification_result(pilot))
        text = _classification_result(pilot)
    assert client.calls == [("choice", "Totally tubular, dude.")]
    assert "your text" in text and "1/1 answered" in text


async def test_classification_screen_without_credentials(offline_env, monkeypatch):
    client, _, _ = _classify_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "")
    async with SampleApp().run_test(size=(140, 50)) as pilot:
        pilot.app.show_screen("classification")
        await pilot.pause()
        await pilot.click("#classify")
        await _wait_for(
            pilot, lambda: "needs GOOGLE_GEMINI_API_KEY" in _classification_result(pilot)
        )
    assert client.calls == []


async def test_classification_screen_compares_engines(offline_env, monkeypatch):
    from textual.widgets import Select

    _classify_env(monkeypatch)
    async with SampleApp().run_test(size=(140, 50)) as pilot:
        pilot.app.show_screen("classification")
        await pilot.pause()
        pilot.app.query_one("#case", Select).value = "sarcasm"
        await _wait_for(pilot, lambda: "sarcastic" in _classification_result(pilot))
        await pilot.click("#compare")
        await _wait_for(pilot, lambda: "Engines agree" in _classification_result(pilot))
        text = _classification_result(pilot)
    assert "Engines agree on 5 of 5 items." in text
    assert "openai-decisions (no OpenAI credentials)" in text


async def test_classification_screen_describes_pictures_first(offline_env, monkeypatch):
    from textual.widgets import Select

    client, _, describer = _classify_env(monkeypatch)
    async with SampleApp().run_test(size=(140, 50)) as pilot:
        pilot.app.show_screen("classification")
        await pilot.pause()
        pilot.app.query_one("#case", Select).value = "traffic"
        await _wait_for(pilot, lambda: "described first" in _classification_result(pilot))
        await pilot.click("#classify")
        await _wait_for(pilot, lambda: "answered" in _classification_result(pilot))
        text = _classification_result(pilot)
    assert describer.calls == 4
    assert {call[1] for call in client.calls} == {describer.text}
    assert "seen: Three lamps; the top one is lit red." in text


# ── caller tags and the Observability screen ─────────────────────────


def _tags_supported() -> bool:
    from sample_ai_api_unified import call_tags

    return call_tags.supported()


needs_tags = pytest.mark.skipif(not _tags_supported(), reason="needs ai-api-unified 4.11")


def _options(select) -> list:
    return [value for _label, value in select._options]


async def test_sidebar_pickers_offer_the_lists_and_save_the_pick(offline_env):
    from textual.widgets import Select

    async with SampleApp().run_test(size=(120, 44)) as pilot:
        await pilot.pause()
        customer = pilot.app.query_one("#pick-customer_id", Select)
        project = pilot.app.query_one("#pick-project_name", Select)
        assert _options(customer) == ["", "cus_acme", "cus_globex"]
        assert _options(project) == ["", "support-bot", "doc-search"]

        customer.value = "cus_acme"
        await pilot.pause()
        assert os.environ["SAMPLE_CUSTOMER_ID"] == "cus_acme"
        notices = len(pilot.app._notifications)

        # Rebuilding the pickers keeps the pick and posts no notice.
        pilot.app.refresh_tag_pickers()
        await pilot.pause()
        await pilot.pause()
        assert os.environ["SAMPLE_CUSTOMER_ID"] == "cus_acme"
        assert customer.value == "cus_acme"
        assert len(pilot.app._notifications) == notices


@needs_tags
async def test_screen_calls_run_with_the_picked_tags(offline_env):
    from ai_api_unified.middleware import get_observability_context

    from sample_ai_api_unified import call_tags
    from sample_ai_api_unified.tui.screens.completions import CompletionsScreen

    call_tags.select(call_tags.CUSTOMER, "cus_globex")
    call_tags.select(call_tags.PROJECT, "doc-search")
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CompletionsScreen)
        seen: dict = {}
        screen.run_blocking(lambda: dict(get_observability_context().tags), on_success=seen.update)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert seen == {"customer_id": "cus_globex", "project_name": "doc-search"}


@needs_tags
async def test_middleware_saves_the_caller_tag_lists(offline_env, monkeypatch, tmp_path):
    from textual.widgets import Select

    from sample_ai_api_unified import paths

    monkeypatch.setattr(paths, "MIDDLEWARE_YAML_PATH", tmp_path / "middleware.yaml")
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        pilot.app.show_screen("middleware")
        await pilot.pause()
        screen = pilot.app.query_one(SCREENS["middleware"])
        screen.query_one("#tag-values-customer_id", Input).value = "cus_acme, cus_initech"
        screen.query_one("#tag-values-project_name", Input).value = "x" * 200
        screen._on_save_tags()
        await pilot.pause()
        assert "Not saved" in screen._last_result
        assert os.environ["SAMPLE_CUSTOMER_IDS"] == "cus_acme,cus_globex"

        screen.query_one("#tag-values-project_name", Input).value = "billing"
        screen._on_save_tags()
        await pilot.pause()
        assert os.environ["SAMPLE_CUSTOMER_IDS"] == "cus_acme,cus_initech"
        assert os.environ["SAMPLE_PROJECTS"] == "billing"
        picker = pilot.app.query_one("#pick-customer_id", Select)
        assert _options(picker) == ["", "cus_acme", "cus_initech"]


async def test_observability_screen_filters_by_each_tag(offline_env, monkeypatch, tmp_path):
    import logging

    from textual.widgets import Select

    from sample_ai_api_unified import obs, paths

    monkeypatch.setattr(paths, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(paths, "MIDDLEWARE_YAML_PATH", tmp_path / "middleware.yaml")
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        obs.clear()
        logger = logging.getLogger(obs.OBSERVABILITY_LOGGERS[2])
        for customer, project, usd in (
            ("cus_acme", "support-bot", "0.0011"),
            ("cus_globex", "doc-search", "0.0022"),
            ("cus_globex", "support-bot", "0.0033"),
        ):
            logger.info(
                "%s %s",
                "ai_api_call_cost",
                {
                    "usd_cost": usd,
                    "model": "claude-haiku-5-5",
                    "tag_customer_id": customer,
                    "tag_project_name": project,
                },
            )
        pilot.app.show_screen("observability")
        await pilot.pause()
        await pilot.pause()
        screen = pilot.app.query_one(SCREENS["observability"])
        assert "$0.006600" in screen._last_result

        screen.query_one("#filter-project_name", Select).value = "support-bot"
        await pilot.pause()
        assert "$0.004400" in screen._last_result
        assert "$0.002200" not in screen._last_result

        screen.query_one("#filter-customer_id", Select).value = "cus_globex"
        await pilot.pause()
        assert "customer cus_globex · project support-bot" in screen._last_result
        assert "$0.003300" in screen._last_result
        assert "$0.001100" not in screen._last_result
