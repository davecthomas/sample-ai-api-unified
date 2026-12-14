"""Whether a capability can run here, and how the app says why not."""

from __future__ import annotations

import pytest

pytest.importorskip("ai_api_unified")

from sample_ai_api_unified import readiness  # noqa: E402


def test_an_engine_with_credentials_can_run(monkeypatch):
    monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert readiness.unready_reason("completions") == ""


def test_a_missing_key_is_named(monkeypatch):
    monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert readiness.unready_reason("completions") == (
        "openai: no OpenAI credentials (OPENAI_API_KEY). Add credentials on the Providers screen."
    )


def test_no_engine_selected(monkeypatch):
    monkeypatch.delenv("COMPLETIONS_ENGINE", raising=False)
    assert readiness.unready_reason("completions").startswith("No Completions engine")


def test_an_engine_the_menu_does_not_list_is_left_to_the_library(monkeypatch):
    monkeypatch.setenv("COMPLETIONS_ENGINE", "some-future-engine")
    assert readiness.unready_reason("completions") == ""


def test_gemini_decisions_needs_the_api_key_even_with_a_service_account(monkeypatch):
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "")
    selector = "google-gemini-decisions"
    assert readiness.engine_unready("classification", selector) == "needs GOOGLE_GEMINI_API_KEY"
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "key")
    assert readiness.engine_unready("classification", selector) == ""


def test_veo_needs_a_service_account(monkeypatch):
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    reason = readiness.model_unready("videos", "google-gemini", "veo-3.1-generate-001")
    assert "Vertex AI only" in reason and "GOOGLE_AUTH_METHOD=service_account" in reason
    assert reason.endswith("or pick gemini-omni-1.2-flash.")


def test_veo_needs_a_region_other_than_global(monkeypatch):
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    monkeypatch.setenv("GOOGLE_LOCATION", "global")
    reason = readiness.model_unready("videos", "google-gemini", "veo-3.1-lite-generate-001")
    assert "GOOGLE_LOCATION" in reason and "us-central1" in reason
    monkeypatch.setenv("GOOGLE_LOCATION", "us-central1")
    assert readiness.model_unready("videos", "google-gemini", "veo-3.1-lite-generate-001") == ""


def test_omni_runs_under_either_google_auth(monkeypatch):
    for auth in ("api_key", "service_account"):
        monkeypatch.setenv("GOOGLE_AUTH_METHOD", auth)
        monkeypatch.setenv("GOOGLE_LOCATION", "global")
        assert readiness.model_unready("videos", "google-gemini", "gemini-omni-1.2-flash") == ""


def test_the_selected_veo_model_makes_videos_unready(monkeypatch):
    monkeypatch.setenv("VIDEO_ENGINE", "google-gemini")
    monkeypatch.setenv("VIDEO_MODEL_NAME", "veo-3.1-fast-generate-001")
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "key")
    assert "Vertex AI only" in readiness.unready_reason("videos")


def test_the_default_engine_is_the_first_ready_one_in_the_menu(monkeypatch):
    for key in ("GOOGLE_GEMINI_API_KEY", "OPENAI_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    assert readiness.default_engine("classification") == "claude"
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    assert readiness.default_engine("classification") == "jev"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    assert readiness.default_engine("classification") == "google-gemini-decisions"


def test_python_comes_before_credentials(monkeypatch):
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_PROFILE", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    # Nova Sonic needs Python 3.12 and CI also runs 3.11, so pin the answer.
    monkeypatch.setattr(readiness, "min_python", lambda capability, selector: None)
    assert readiness.engine_unready("speech_to_speech", "nova-sonic") == (
        "no AWS Bedrock credentials"
    )
    monkeypatch.setattr(readiness, "min_python", lambda capability, selector: (99, 0))
    assert readiness.engine_unready("speech_to_speech", "nova-sonic") == "needs Python 99.0"


def test_min_python_comes_from_the_library_registry():
    assert readiness.min_python("speech_to_speech", "nova-sonic") == (3, 12)
    assert readiness.min_python("speech_to_speech", "openai-realtime") is None
    assert readiness.min_python("speech_to_speech", "no-such-engine") is None


def test_an_old_python_says_which_python_runs(monkeypatch):
    monkeypatch.setenv("SPEECH_TO_SPEECH_ENGINE", "nova-sonic")
    monkeypatch.setattr(readiness, "min_python", lambda capability, selector: (99, 0))
    assert readiness.unready_reason("speech_to_speech").startswith(
        "nova-sonic needs Python 99.0; this app runs on 3."
    )
