"""Model fallback and the retry policy: chain settings, route notes, the
failover demo, and the retry policy menu. All offline."""

import pytest

pytest.importorskip("ai_api_unified")

import ai_api_unified as aiu  # noqa: E402
from textual.widgets import Static  # noqa: E402

from sample_ai_api_unified import envfile, fallback  # noqa: E402
from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402


class _RoutedClient:
    """Mimics AiFallbackCompletions' route introspection."""

    def __init__(self, served_index):
        self.candidates = [
            aiu.AIFallbackCandidate(engine="claude", model="claude-opus-5"),
            aiu.AIFallbackCandidate(engine="google-gemini", model="gemini-3.8-flash"),
        ]
        self.last_route = self.candidates[served_index]


def test_route_note_empty_for_plain_client_and_primary():
    assert fallback.route_note(object()) == ""
    assert fallback.route_note(_RoutedClient(0)) == ""


def test_route_note_names_the_fallback_that_served():
    note = fallback.route_note(_RoutedClient(1))
    assert "google-gemini:gemini-3.8-flash" in note
    assert "claude:claude-opus-5" in note


def test_set_and_clear_chain_round_trip(offline_env, monkeypatch):
    monkeypatch.delenv(fallback.FALLBACKS_ENV, raising=False)
    monkeypatch.delenv(fallback.FALLBACK_ON_ENV, raising=False)
    assert fallback.current_chain() == ""
    fallback.set_chain(fallback.GEMINI_FALLBACK, fallback.FALLBACK_ON_WITH_MODEL)
    assert envfile.get_env(fallback.FALLBACKS_ENV) == "google-gemini:gemini-3.8-flash"
    assert "model_unavailable" in fallback.current_fallback_on()
    # Choosing the default unsets the reasons, so the library default applies.
    fallback.set_chain(fallback.GEMINI_FALLBACK, fallback.DEFAULT_FALLBACK_ON)
    assert envfile.get_env(fallback.FALLBACK_ON_ENV) == ""
    assert fallback.current_chain() == fallback.GEMINI_FALLBACK
    fallback.clear_chain()
    assert fallback.current_chain() == ""
    assert fallback.current_fallback_on() == fallback.DEFAULT_FALLBACK_ON


def test_same_reasons_ignores_order_case_and_spaces():
    assert fallback.same_reasons(
        "auth_rejected, QUOTA_EXHAUSTED,rate_limited,unavailable", fallback.DEFAULT_FALLBACK_ON
    )
    assert not fallback.same_reasons(
        "unavailable,rate_limited,quota_exhausted", fallback.DEFAULT_FALLBACK_ON
    )


def test_default_fallback_on_matches_library_default():
    """The sample writes the default reasons to .env; they must match the library's."""
    assert set(fallback.DEFAULT_FALLBACK_ON.split(",")) == {
        reason.value for reason in aiu.DEFAULT_FALLBACK_REASONS
    }


def test_gemini_fallback_engine_is_registered():
    from ai_api_unified.ai_provider_registry import get_ai_provider_spec

    assert get_ai_provider_spec("completions", fallback.GEMINI_FALLBACK_ENGINE) is not None


def test_gemini_fallback_model_is_the_library_default_and_current():
    """The fallback tracks the library's Gemini default, and that model is not
    deprecated or retired in the pricing registry."""
    from ai_api_unified.pricing import get_model_info

    gemini = pytest.importorskip("ai_api_unified.completions.ai_google_gemini_completions")
    assert fallback.GEMINI_FALLBACK_MODEL == gemini.DEFAULT_FALLBACK_MODEL
    info = get_model_info("google", fallback.GEMINI_FALLBACK_MODEL)
    assert info is not None and info.status.value == "active"


async def test_failover_demo_shows_serving_candidate(offline_env, monkeypatch):
    calls = {}

    class _DemoClient:
        candidates = [
            aiu.AIFallbackCandidate(engine="google-gemini", model="no-such-model-failover-demo"),
            aiu.AIFallbackCandidate(engine="google-gemini", model="gemini-3.8-flash"),
        ]

        def send_conversation(self, system_prompt, messages, **kwargs):
            return aiu.AITurnResult(
                text="A Merkle tree hashes pairs up to one root.",
                tool_calls=[],
                finish_reason=aiu.AIFinishReason("complete"),
                raw_content={"role": "assistant"},
                usage=aiu.AITokenUsage(
                    input_tokens=10, output_tokens=5, cached_input_tokens=0, total_tokens=15
                ),
                provider_engine="google-gemini",
                model_name="gemini-3.8-flash",
            )

    def factory(**kwargs):
        calls.update(kwargs)
        return _DemoClient()

    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(factory))
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("conversation")
        await pilot.pause()
        screen = pilot.app.query_one("ConversationScreen")
        await pilot.click("#failover")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        out = str(screen.query_one("#result", Static).renderable)
    assert calls["model_name"] == "no-such-model-failover-demo"
    assert calls["fallbacks"] == [("google-gemini", "gemini-3.8-flash")]
    assert aiu.AiFallbackReason.MODEL_UNAVAILABLE in calls["fallback_on"]
    # The configured-model check would refuse the missing primary at build
    # time, so the demo turns it off for this one client.
    assert calls["config"] == {"model_check": {"mode": "off"}}
    assert "served by google-gemini:gemini-3.8-flash" in out
    assert "hashes pairs up to one root" in out


async def test_retry_policy_selector_persists(offline_env, monkeypatch):
    from sample_ai_api_unified import envfile

    captured = {}

    def fake_set(values):
        captured.update(values)
        for key, value in values.items():
            monkeypatch.setenv(key, value)

    monkeypatch.setattr(envfile, "set_env_values", fake_set)
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("providers")
        await pilot.pause()
        screen = pilot.app.query_one("ProvidersScreen")
        # Default before any change.
        assert "retry policy: default" in str(screen.query_one("#retry-line", Static).renderable)
        await pilot.click("#retry")
        await pilot.pause()
        await pilot.press("down")  # move off "default (current)" to "none"
        await pilot.press("enter")
        await pilot.pause()
        assert captured.get("COMPLETIONS_RETRY_POLICY") == "none"
        assert "retry policy: none" in str(screen.query_one("#retry-line", Static).renderable)
