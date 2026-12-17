"""How a failed call reaches the user and the log.

``describe`` turns an exception into a ``CallError``: how serious it is, a
short headline, the exception's own message, and what to do next. The
library's exception types decide the headline and the hint. An exception the
library did not raise is a bug in this app.

``report`` does the same and writes the failure to the app's logger, which
``obs.enable_file_logging`` mirrors to ``logs/observability-<date>.log``. A
screen calls ``CapabilityScreen.report_error``, which reports and shows it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from ai_api_unified import (
    AiBuiltinToolDeniedError,
    AiGuardrailBlockedError,
    AiModelDeniedError,
    AiModelRequiredError,
    AiModelUnreachableError,
    AiProviderCapabilityUnsupportedError,
    AiProviderRequestError,
    AiSpeechToTextFallbackError,
    StructuredOutputValidationError,
    StructuredResponseTokenLimitError,
)
from ai_api_unified.ai_provider_exceptions import (
    AiProviderConfigurationError,
    AiProviderDependencyUnavailableError,
    AiProviderError,
    AiProviderRefusalError,
    AiProviderTurnPausedError,
)
from ai_api_unified.middleware import AiObservabilityTagError
from ai_api_unified.middleware.redaction_exceptions import (
    PiiRedactionDependencyUnavailableError,
    PiiRedactionError,
)
from ai_api_unified.speech_to_speech import AISpeechToSpeechSessionClosedError
from rich.markup import escape

LOGGER = logging.getLogger("sample_ai_api_unified")

WARNING = "warning"
ERROR = "error"

PROVIDERS_HINT = "Check the engine and keys on the Providers screen."
MISSING_PACKAGE = "A package this call needs is not installed"
MISSING_PACKAGE_HINT = "Run make setup-local (or make setup-pypi) to install every extra."


class AudioDeviceError(RuntimeError):
    """The microphone or speakers could not be opened."""


@dataclass(frozen=True)
class CallError:
    """One failure, worded for the person who started the call."""

    severity: str
    headline: str
    message: str
    hint: str = ""
    #: True for an exception the library did not raise: a bug in this app.
    unexpected: bool = False

    def markup(self) -> str:
        """Rich markup for a result pane: headline, message, then the hint."""
        color = "yellow" if self.severity == WARNING else "red"
        lines = [f"[bold {color}]{escape(self.headline)}[/bold {color}]"]
        lines.append(f"[{color}]{escape(self.message)}[/{color}]")
        if self.hint:
            lines.append(f"[dim]{escape(self.hint)}[/dim]")
        return "\n".join(lines)

    def short(self, length: int = 90) -> str:
        """One plain line for a table cell: the headline, then the message's
        first line cut to ``length`` characters."""
        first_line = self.message.strip().splitlines()[0] if self.message.strip() else ""
        if len(first_line) > length:
            first_line = first_line[: length - 1] + "…"
        return f"{self.headline}: {first_line}" if first_line else self.headline


def _request_error(error: AiProviderRequestError) -> CallError:
    parts = []
    if error.status_code is not None:
        parts.append(f"HTTP {error.status_code}")
    if error.fallback_reason is not None:
        parts.append(str(getattr(error.fallback_reason, "value", error.fallback_reason)))
    headline = "The provider refused the request"
    if parts:
        headline += f" ({', '.join(parts)})"
    hint = "This can pass; try again." if error.is_transient else ""
    return CallError(ERROR, headline, str(error), hint)


def _guardrail(error: AiGuardrailBlockedError) -> CallError:
    if error.source == "tool_result":
        # The check read what a tool returned, such as a fetched page.
        side = "a tool result"
    else:
        side = "the answer" if error.direction == "output" else "the request"
    return CallError(
        WARNING,
        f"Guardrails blocked {side}",
        f"{error.check} check, decided by {error.backend}.",
        "Change the text, or the guardrail settings on the Middleware screen.",
    )


def _structured_invalid(error: StructuredOutputValidationError) -> CallError:
    return CallError(
        ERROR,
        "The answer did not match the schema",
        str(error),
        f"Raw answer: {error.raw_text[:200]}" if error.raw_text else "",
    )


def _speech_to_text(error: AiSpeechToTextFallbackError) -> CallError:
    tried = "; ".join(f"{a.engine}: {a.error_type}: {a.message}" for a in error.attempts)
    return CallError(ERROR, "Every transcription engine failed", tried)


# Most specific first: the first matching type decides the wording.
_RULES: tuple[tuple[type[BaseException], Callable[[BaseException], CallError]], ...] = (
    (
        AiProviderCapabilityUnsupportedError,
        lambda e: CallError(
            WARNING,
            "This engine does not do that",
            str(e),
            "Change what the call asks for, or pick another engine or model with Engine….",
        ),
    ),
    (
        AiBuiltinToolDeniedError,
        lambda e: CallError(
            WARNING,
            "models.json does not allow this built-in tool",
            str(e),
            "Change the built-in tool lists on the Providers screen.",
        ),
    ),
    (
        AiProviderRefusalError,
        lambda e: CallError(WARNING, "The provider declined the request", str(e)),
    ),
    (
        AiProviderTurnPausedError,
        lambda e: CallError(
            WARNING,
            "The model was still running its tools",
            str(e),
            "Send it on the Conversation screen, where Continue resumes a paused turn.",
        ),
    ),
    (
        AiModelRequiredError,
        lambda e: CallError(
            ERROR, "This engine needs a model name", str(e), "Pick one with Model…."
        ),
    ),
    (
        AiModelDeniedError,
        lambda e: CallError(
            ERROR,
            "The configured allow or deny list refuses this model",
            str(e),
            "Pick another model, or change the allow and deny lists in models.json.",
        ),
    ),
    (
        AiModelUnreachableError,
        lambda e: CallError(ERROR, "The model could not be reached", str(e), PROVIDERS_HINT),
    ),
    (
        AiProviderDependencyUnavailableError,
        lambda e: CallError(ERROR, MISSING_PACKAGE, str(e), MISSING_PACKAGE_HINT),
    ),
    (
        AiProviderConfigurationError,
        lambda e: CallError(ERROR, "Configuration problem", str(e), PROVIDERS_HINT),
    ),
    # A library module that needs an extra, such as ai_api_unified.adk.
    (ImportError, lambda e: CallError(ERROR, MISSING_PACKAGE, str(e), MISSING_PACKAGE_HINT)),
    (AiGuardrailBlockedError, _guardrail),  # type: ignore[arg-type]
    (StructuredOutputValidationError, _structured_invalid),  # type: ignore[arg-type]
    (AiSpeechToTextFallbackError, _speech_to_text),  # type: ignore[arg-type]
    (AiProviderRequestError, _request_error),  # type: ignore[arg-type]
    (
        StructuredResponseTokenLimitError,
        lambda e: CallError(
            WARNING,
            "The answer ran past the token limit",
            str(e),
            "Raise the maximum response tokens.",
        ),
    ),
    (
        AISpeechToSpeechSessionClosedError,
        lambda e: CallError(WARNING, "The session is closed", str(e), "Press Start again."),
    ),
    (
        PiiRedactionDependencyUnavailableError,
        lambda e: CallError(
            ERROR,
            "PII redaction needs an extra package",
            str(e),
            "Run make setup-local to install the PII extra and its spaCy model.",
        ),
    ),
    (PiiRedactionError, lambda e: CallError(ERROR, "PII redaction failed", str(e))),
    (
        AiObservabilityTagError,
        lambda e: CallError(
            ERROR, "The library refused a caller tag", str(e), "Fix it on the Middleware screen."
        ),
    ),
    (AiProviderError, lambda e: CallError(ERROR, "The provider call failed", str(e))),
    (
        AudioDeviceError,
        lambda e: CallError(
            ERROR,
            "The microphone or speakers could not be opened",
            str(e),
            "Audio goes through PortAudio. On Linux install libportaudio2; on macOS give "
            "your terminal microphone access in System Settings > Privacy & Security.",
        ),
    ),
    (
        NotImplementedError,
        lambda e: CallError(WARNING, "Not available on this engine or model", str(e)),
    ),
    (
        ValueError,
        lambda e: CallError(ERROR, "The library refused the arguments", str(e)),
    ),
)


def describe(error: BaseException) -> CallError:
    """What to tell the user about ``error``."""
    for error_type, build in _RULES:
        if isinstance(error, error_type):
            return build(error)
    return CallError(
        ERROR,
        f"Unexpected {type(error).__name__}",
        str(error),
        "This is a bug in the sample app. The traceback is in the log file under ./logs.",
        unexpected=True,
    )


def report(error: BaseException, *, action: str) -> CallError:
    """Describe ``error`` and log it. A bug in this app is logged with its traceback."""
    described = describe(error)
    if described.unexpected:
        LOGGER.error("%s failed", action, exc_info=error)
    else:
        LOGGER.warning("%s failed: %s: %s", action, type(error).__name__, described.message)
    return described
