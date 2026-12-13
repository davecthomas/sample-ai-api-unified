"""Per-call options for a prompt, as the library takes them.

The Completions screen collects these in its options panel. ``params`` builds
the ``other_params`` every completions call takes, and ``call_kwargs`` adds
the arguments only ``send_prompt_with_result`` and its async twin take.
"""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: ``AIThinkingLevel`` values. An empty choice follows the client's setting.
THINKING_LEVELS: tuple[str, ...] = ("off", "minimal", "low", "medium", "high", "max")
#: ``AIPromptCacheRetention`` values for a prompt-cache hint.
PROMPT_CACHE_RETENTIONS: tuple[str, ...] = ("default", "extended")
#: The per-call response-cache option: use it, skip it, or call the provider
#: and refresh the stored answer.
RESPONSE_CACHE_MODES: tuple[str, ...] = ("on", "off", "bypass")


@dataclass(frozen=True)
class PromptOptions:
    system_prompt: str = ""
    max_response_tokens: int | None = None
    request_timeout_seconds: float | None = None
    thinking: str = ""
    prompt_cache: str = ""
    response_cache: str = ""
    #: ``engine:model`` for this call alone; empty uses the client's model.
    model_pin: str = ""
    images: tuple[Path, ...] = ()

    def params(self) -> Any:
        """``AICompletionsPromptParamsBase`` holding the system prompt, thinking
        level, cache settings, and images. Every engine takes the base class."""
        from ai_api_unified import (
            AIPromptCacheHint,
            AIPromptCacheRetention,
            AIThinkingLevel,
            SupportedDataType,
        )
        from ai_api_unified.ai_base import AICompletionsPromptParamsBase

        fields: dict[str, Any] = {}
        if self.system_prompt:
            fields["system_prompt"] = self.system_prompt
        if self.thinking:
            fields["thinking"] = AIThinkingLevel(self.thinking)
        if self.prompt_cache:
            retention = AIPromptCacheRetention(self.prompt_cache)
            fields["prompt_cache"] = AIPromptCacheHint(retention=retention)
        if self.response_cache:
            fields["cache"] = self.response_cache
        if self.images:
            fields["included_types"] = [SupportedDataType.IMAGE] * len(self.images)
            fields["included_data"] = [path.read_bytes() for path in self.images]
            fields["included_mime_types"] = [image_mime_type(path) for path in self.images]
        return AICompletionsPromptParamsBase(**fields)

    def call_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``send_prompt_with_result``."""
        return {
            "max_response_tokens": self.max_response_tokens,
            "request_timeout_seconds": self.request_timeout_seconds,
            "other_params": self.params(),
            "model": self.model_pin or None,
        }

    def labels(self) -> list[str]:
        """A few words for each option that differs from the default."""
        labels = []
        if self.system_prompt:
            labels.append("system prompt")
        if self.max_response_tokens is not None:
            labels.append(f"max {self.max_response_tokens} tokens")
        if self.request_timeout_seconds is not None:
            labels.append(f"{self.request_timeout_seconds:g}s timeout")
        if self.thinking:
            labels.append(f"thinking {self.thinking}")
        if self.prompt_cache:
            labels.append(f"prompt cache {self.prompt_cache}")
        if self.response_cache:
            labels.append(f"response cache {self.response_cache}")
        if self.model_pin:
            labels.append(f"pinned to {self.model_pin}")
        if self.images:
            count = len(self.images)
            labels.append(f"{count} image{'s' if count != 1 else ''}")
        return labels

    def ignored_by_streaming(self) -> list[str]:
        """The options ``send_prompt_streaming`` has no argument for."""
        ignored = []
        if self.max_response_tokens is not None:
            ignored.append("max tokens")
        if self.request_timeout_seconds is not None:
            ignored.append("timeout")
        if self.model_pin:
            ignored.append("model pin")
        return ignored


def image_mime_type(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    return mime or "image/png"
