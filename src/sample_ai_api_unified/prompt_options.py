"""Per-call options for a prompt, as the library takes them.

A screen collects these in its options panel. Two call families take them in
different places:

- ``send_prompt_with_result``, ``send_prompt_streaming``, and ``count_tokens``
  take ``other_params`` (``params``), plus the arguments in ``call_kwargs``.
- ``send_conversation`` and ``send_structured_output`` take keyword arguments
  and a ``provider_options`` dict (``turn_kwargs``), with images as media
  parts in the user message (``user_message``).

Built-in tools (library 4.15) are tools the provider runs, such as web search.
Both families take them: in ``other_params`` and as ``builtin_tools=``.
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
    #: Conversation and structured calls only.
    temperature: float | None = None
    #: Conversation and structured calls only: answer from the primary model,
    #: without the fallback chain.
    no_fallback: bool = False
    #: Built-in tool kinds to offer, such as "web_search", with the limits
    #: that apply to each of them.
    builtin_tools: tuple[str, ...] = ()
    builtin_max_uses: int | None = None
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()

    def builtin_tool_entries(self) -> list[dict[str, Any]]:
        """One entry per built-in tool, in the dict form the library takes."""
        limits: dict[str, Any] = {}
        if self.builtin_max_uses is not None:
            limits["max_uses"] = self.builtin_max_uses
        if self.allowed_domains:
            limits["allowed_domains"] = list(self.allowed_domains)
        if self.blocked_domains:
            limits["blocked_domains"] = list(self.blocked_domains)
        return [{"kind": kind, **limits} for kind in self.builtin_tools]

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
        if self.builtin_tools:
            fields["builtin_tools"] = self.builtin_tool_entries()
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

    def turn_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``send_conversation`` and
        ``send_structured_output``, leaving out what is not set. Only
        ``send_conversation`` takes built-in tools."""
        from ai_api_unified import AIPromptCacheHint, AIPromptCacheRetention

        provider_options: dict[str, Any] = {}
        if self.thinking:
            provider_options["thinking_level"] = self.thinking
        if self.response_cache:
            provider_options["cache"] = self.response_cache
        if self.model_pin:
            provider_options["model"] = self.model_pin
        if self.no_fallback:
            provider_options["fallback"] = "none"
        kwargs: dict[str, Any] = {
            "max_response_tokens": self.max_response_tokens,
            "request_timeout_seconds": self.request_timeout_seconds,
            "temperature": self.temperature,
            "provider_options": provider_options or None,
            "builtin_tools": self.builtin_tool_entries() or None,
        }
        if self.prompt_cache:
            retention = AIPromptCacheRetention(self.prompt_cache)
            kwargs["prompt_cache"] = AIPromptCacheHint(retention=retention)
        return {key: value for key, value in kwargs.items() if value is not None}

    def user_message(self, text: str) -> dict[str, Any]:
        """A user message holding ``text`` and the attached images."""
        if not self.images:
            return {"role": "user", "content": text}
        from ai_api_unified import media_part

        parts = [{"type": "text", "text": text}]
        parts += [
            media_part(path.read_bytes(), image_mime_type(path), filename=path.name)
            for path in self.images
        ]
        return {"role": "user", "content": parts}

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
        if self.temperature is not None:
            labels.append(f"temperature {self.temperature:g}")
        if self.no_fallback:
            labels.append("no fallback")
        labels += [kind.replace("_", " ") for kind in self.builtin_tools]
        return labels

    def not_in_params(self, *, max_tokens_taken: bool = False) -> list[str]:
        """The options ``other_params`` cannot carry, for a call that takes
        nothing else: ``send_prompt_streaming``, and ``strict_schema_prompt``
        (which also takes max tokens)."""
        unused = {
            "max tokens": self.max_response_tokens is not None and not max_tokens_taken,
            "timeout": self.request_timeout_seconds is not None,
            "model pin": bool(self.model_pin),
            "temperature": self.temperature is not None,
            "no fallback": self.no_fallback,
        }
        return [name for name, is_set in unused.items() if is_set]


def parse_positive(text: str, what: str, kind: type) -> int | float | None:
    """A number above 0 typed into a field, or None for an empty field."""
    text = text.strip()
    if not text:
        return None
    try:
        value = kind(text)
    except ValueError:
        raise ValueError(f"{what} must be a number.") from None
    if value <= 0:
        raise ValueError(f"{what} must be more than 0.")
    return value


def parse_temperature(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError("Temperature must be a number.") from None
    if not 0 <= value <= 2:
        raise ValueError("Temperature must be from 0 to 2.")
    return value


def parse_domains(text: str) -> tuple[str, ...]:
    """Domains typed as a list separated by commas or spaces. The library
    refuses a scheme or a path, so the user sees its message for those."""
    return tuple(part for part in text.replace(",", " ").split() if part)


def image_mime_type(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    return mime or "image/png"
