"""Shared pytest fixtures for the TUI tests."""

import pytest

pytest.importorskip("ai_api_unified")

from sample_ai_api_unified.tui import app as tui_app  # noqa: E402


@pytest.fixture(autouse=True)
def caller_tag_env(monkeypatch):
    """Known caller-tag lists and no picks, restored after each test.

    Picking a tag writes os.environ directly, so without this one test's pick
    would tag the calls of every test after it.
    """
    monkeypatch.setenv("SAMPLE_CUSTOMER_IDS", "cus_acme,cus_globex")
    monkeypatch.setenv("SAMPLE_PROJECTS", "support-bot,doc-search")
    monkeypatch.setenv("SAMPLE_CUSTOMER_ID", "")
    monkeypatch.setenv("SAMPLE_PROJECT", "")


@pytest.fixture()
def offline_env(monkeypatch, tmp_path):
    """Stop the app touching the real .env, and give a deterministic config."""
    monkeypatch.setattr(tui_app.envfile, "ensure_env_file", lambda: None)
    monkeypatch.setattr(tui_app.envfile, "reload_env", lambda: None)
    # Don't create the real ./logs dir or attach a file handler during UI tests;
    # obs.enable_file_logging is covered directly in test_obs.
    monkeypatch.setattr(
        tui_app.obs, "enable_file_logging", lambda *a, **k: tmp_path / "session.log"
    )
    # Redirect any .env write (e.g. a model heal) to a throwaway file so no test
    # can mutate the developer's real .env in the repo root.
    from sample_ai_api_unified import paths

    monkeypatch.setattr(paths, "ENV_PATH", tmp_path / ".env")
    # The ADK screen opens its session store when it mounts.
    monkeypatch.setattr(paths, "ADK_SESSIONS_PATH", tmp_path / "adk_sessions.db")
    # A blank AI_MODELS_CONFIG turns models.json off, so a developer's own
    # file cannot change what the library offers in a test.
    monkeypatch.setenv("AI_MODELS_CONFIG", "")
    from sample_ai_api_unified import builtin_tools

    builtin_tools.forget()
    monkeypatch.setenv("COMPLETIONS_ENGINE", "google-gemini")
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "test-key")
    yield
