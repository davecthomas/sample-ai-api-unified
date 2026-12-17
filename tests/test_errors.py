"""The one path from an exception to the user's message and the log."""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("ai_api_unified")

import ai_api_unified as aiu  # noqa: E402
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiFallbackReason,
    AiProviderConfigurationError,
    AiProviderDependencyUnavailableError,
)
from textual.widgets import Static  # noqa: E402

from sample_ai_api_unified import errors  # noqa: E402
from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402


@pytest.mark.parametrize(
    ("error", "severity", "headline"),
    [
        (
            aiu.AiProviderCapabilityUnsupportedError("no async"),
            errors.WARNING,
            "This engine does not do that",
        ),
        (aiu.AiModelRequiredError("name one"), errors.ERROR, "This engine needs a model name"),
        (
            AiProviderDependencyUnavailableError("pip install it"),
            errors.ERROR,
            "A package this call needs is not installed",
        ),
        (
            ImportError("ai_api_unified.adk needs google-adk."),
            errors.ERROR,
            "A package this call needs is not installed",
        ),
        (AiProviderConfigurationError("no key"), errors.ERROR, "Configuration problem"),
        (
            aiu.AiProviderRequestError(
                "busy", status_code=503, fallback_reason=AiFallbackReason.UNAVAILABLE
            ),
            errors.ERROR,
            "The provider refused the request (HTTP 503, unavailable)",
        ),
        (
            aiu.StructuredResponseTokenLimitError(
                message="cut off",
                provider_name="claude",
                model_name="m",
                max_response_tokens=8,
                minimum_supported_tokens=16,
            ),
            errors.WARNING,
            "The answer ran past the token limit",
        ),
        (
            errors.AudioDeviceError("no PortAudio"),
            errors.ERROR,
            "The microphone or speakers could not be opened",
        ),
        (ValueError("bad voice"), errors.ERROR, "The library refused the arguments"),
    ],
)
def test_library_errors_get_a_headline_and_severity(error, severity, headline):
    described = errors.describe(error)
    assert (described.severity, described.headline) == (severity, headline)
    assert described.message == str(error)
    assert not described.unexpected


def test_a_transient_request_error_says_to_try_again():
    error = aiu.AiProviderRequestError("slow down", status_code=429)
    assert errors.describe(error).hint == "This can pass; try again."


def test_an_error_the_library_did_not_raise_is_an_app_bug():
    described = errors.describe(KeyError("missing"))
    assert described.unexpected
    assert described.headline == "Unexpected KeyError"


@pytest.fixture
def app_log(caplog):
    """The app logger's records. The running app stops that logger
    propagating to the root logger, where caplog listens, so the handler goes
    on it directly, with propagation off as in the app."""
    propagate = errors.LOGGER.propagate
    errors.LOGGER.propagate = False
    errors.LOGGER.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=errors.LOGGER.name):
            yield caplog
    finally:
        errors.LOGGER.removeHandler(caplog.handler)
        errors.LOGGER.propagate = propagate


def test_report_logs_a_library_error_as_a_warning(app_log):
    errors.report(aiu.AiModelRequiredError("name one"), action="Sending a prompt")
    [record] = app_log.records
    assert record.levelno == logging.WARNING
    assert "Sending a prompt failed: AiModelRequiredError: name one" in record.getMessage()
    assert record.exc_info is None


def test_report_logs_an_app_bug_with_its_traceback(app_log):
    errors.report(KeyError("missing"), action="Rendering")
    [record] = app_log.records
    assert record.levelno == logging.ERROR
    assert record.exc_info is not None


def test_markup_escapes_the_message():
    error = ValueError("unmatched [/] tag")
    assert "unmatched \\[/] tag" in errors.describe(error).markup()


def test_short_cuts_the_message_and_keeps_the_headline():
    line = errors.describe(ValueError("x" * 200)).short(10)
    assert line == "The library refused the arguments: xxxxxxxxx…"


async def test_set_result_shows_text_that_is_not_valid_markup(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("completions")
        await pilot.pause()
        screen = pilot.app.query_one("CapabilityScreen")
        screen.set_result("result", "a closing tag with no opener: [/]")
        await pilot.pause()
        shown = str(screen.query_one("#result", Static).renderable)
        assert shown == "a closing tag with no opener: [/]"


async def test_a_failure_while_rendering_is_reported(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("completions")
        await pilot.pause()
        screen = pilot.app.query_one("CapabilityScreen")

        def broken_render(value):
            raise KeyError("no such field")

        screen.run_blocking(lambda: "ok", on_success=broken_render, description="A demo call")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        shown = str(screen.query_one("#result", Static).renderable)
        assert "Unexpected KeyError" in shown


async def test_without_a_handler_the_value_is_shown(offline_env):
    async with SampleApp().run_test(size=(120, 44)) as pilot:
        pilot.app.show_screen("completions")
        await pilot.pause()
        screen = pilot.app.query_one("CapabilityScreen")
        screen.run_blocking(lambda: "the answer", description="A demo call")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert str(screen.query_one("#result", Static).renderable) == "the answer"
