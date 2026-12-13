"""Built-in tools: what a model offers, the entries a call sends, and the
files the tools return.

A built-in tool is one the provider defines, such as web search or a code
sandbox. ``client.capabilities.builtin_tool_specs`` maps each kind the model
has, less what the models.json lists deny, to an ``AIBuiltinToolSpec``: a
description, who runs it, whether it can share a turn with the app's own
tools, and its options. There is no lookup without a client, so ``find``
builds one. Building one can call the network, so ``find`` runs on a worker,
and the answer is kept for each engine, model, and version of models.json.

The provider runs most kinds. A few (shell, text editor, apply patch, memory)
ask the caller to do the work, on the user's machine. This app runs none of
them, so ``offered`` leaves them out.
"""

from __future__ import annotations

import json
import mimetypes
from datetime import datetime
from pathlib import Path
from typing import Any

from . import models_config, paths, state

CAPABILITY = "completions"
#: ``AIBuiltinTool`` fields that a spec lists among its options. Every other
#: option goes in the entry's ``options``.
TOOL_FIELDS = ("max_uses", "allowed_domains", "blocked_domains")

Key = tuple[str, str, Any]

_SPECS: dict[Key, dict[str, Any]] = {}


def name(value: Any) -> str:
    """A kind, or another enum, as its plain string."""
    return str(getattr(value, "value", value))


def asks_approval(tool_call: Any) -> bool:
    """Whether a tool call is an MCP server asking before its tool runs. A
    caller-run tool offered by its native name, such as shell, also carries
    ``builtin_tool``, so the kind decides."""
    return tool_call.builtin_tool is not None and name(tool_call.builtin_tool) == "mcp"


def label(kind: str) -> str:
    return kind.replace("_", " ")


# ── the model's tools ────────────────────────────────────────────────


def key() -> Key:
    """What the answer depends on: the engine, the model, and models.json."""
    return (
        state.current_engine(CAPABILITY),
        state.current_model(CAPABILITY),
        models_config.signature(),
    )


def cached(for_key: Key) -> dict[str, Any] | None:
    return _SPECS.get(for_key)


def find(for_key: Key) -> dict[str, Any]:
    """Build a client and keep its built-in tool specs. Blocks on the network."""
    from ai_api_unified import AIFactory

    specs = AIFactory.get_ai_completions_client().capabilities.builtin_tool_specs
    _SPECS[for_key] = {name(kind): spec for kind, spec in specs.items()}
    return _SPECS[for_key]


def forget() -> None:
    _SPECS.clear()


def offered(specs: dict[str, Any]) -> list[Any]:
    """The specs of the tools the provider runs, in the library's order."""
    return [spec for spec in specs.values() if name(spec.runs_on) == "provider"]


# ── the entries a call sends ─────────────────────────────────────────


def parse(option: Any, text: str) -> Any:
    """The value typed for ``option``, by its spec type, or None when blank."""
    what = label(option.name).capitalize()
    text = text.strip()
    if not text:
        return None
    kind = name(option.type)
    if kind == "integer":
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"{what} must be a whole number.") from None
    if kind == "number":
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"{what} must be a number.") from None
    if kind == "string_list":
        # The library refuses an empty list, so a field of only commas is left out.
        return [part for part in text.replace(",", " ").split() if part] or None
    if kind == "object":
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(f"{what} must be a JSON object.") from None
        if not isinstance(value, dict):
            raise ValueError(f"{what} must be a JSON object.")
        return value
    return text


def entry(kind: str, values: dict[str, Any]) -> Any:
    """An ``AIBuiltinTool`` for ``kind`` with the options the user set.

    Raises ValueError with the library's own words when it refuses an entry,
    for example an empty domain list.
    """
    from ai_api_unified import AIBuiltinTool

    fields = {field: values[field] for field in TOOL_FIELDS if field in values}
    options = {option: value for option, value in values.items() if option not in TOOL_FIELDS}
    try:
        return AIBuiltinTool(kind=kind, options=options, **fields)
    except ValueError as error:
        # A pydantic ValidationError: keep its first message, not the report.
        problems = getattr(error, "errors", None)
        message = problems()[0]["msg"] if callable(problems) else str(error)
        message = message.removeprefix("Value error, ")
        raise ValueError(f"{label(kind).capitalize()}: {message}") from None


# ── the files the tools return ───────────────────────────────────────


def save_files(result: Any) -> dict[tuple[int, int], Path]:
    """Write each returned file that holds bytes under ``generated_files``.

    Keyed by the call's and the file's position. A file that has only a
    ``file_id`` stays with the provider, so it has no entry.
    """
    saved: dict[tuple[int, int], Path] = {}
    calls = getattr(result, "builtin_tool_calls", None) or []
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for call_index, call in enumerate(calls):
        for file_index, file in enumerate(call.files):
            if file.data is None:
                continue
            suffix = Path(file.name).suffix if file.name else ""
            suffix = suffix or mimetypes.guess_extension(file.mime_type or "") or ".bin"
            paths.TOOL_FILES_DIR.mkdir(parents=True, exist_ok=True)
            target = (
                paths.TOOL_FILES_DIR
                / f"{name(call.kind)}_{stamp}_{call_index}_{file_index}{suffix}"
            )
            target.write_bytes(file.data)
            saved[(call_index, file_index)] = target
    return saved
