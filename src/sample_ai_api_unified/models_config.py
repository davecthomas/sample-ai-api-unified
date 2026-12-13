"""The models.json file the library reads, and the built-in tool lists in it.

The library reads ``./models.json`` from the working directory, or the file
``AI_MODELS_CONFIG`` names. A blank ``AI_MODELS_CONFIG`` turns the file off,
and a value starting with ``{`` is the document itself. It reads the file
again on every client build, so an edit applies to the next call.

``completions.builtin_tools`` holds an ``allow`` and a ``deny`` list of
``engine:kind`` patterns. A denied tool is missing from the model's specs,
and a call that offers it raises ``AiBuiltinToolDeniedError``. With no lists,
every tool is allowed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ENV = "AI_MODELS_CONFIG"
DEFAULT_NAME = "models.json"


def path() -> Path | None:
    """The file the library reads, or None when the setting names no file."""
    value = os.environ.get(ENV)
    if value is None:
        return Path.cwd() / DEFAULT_NAME
    value = value.strip()
    if not value or value.startswith("{"):
        return None
    return Path(value).expanduser()


def not_editable() -> str:
    """Why the app cannot edit the built-in tool lists, or "" when it can."""
    value = os.environ.get(ENV)
    if value is not None and not value.strip():
        return f"{ENV} is blank, which turns models.json off."
    if value is not None and value.strip().startswith("{"):
        return f"{ENV} holds the models document itself. Edit the lists there."
    file = path()
    if file is not None and file.suffix.lower() in (".yaml", ".yml"):
        return f"The library reads {file}, a YAML file. Edit completions.builtin_tools there."
    return ""


def signature() -> tuple[Any, ...] | None:
    """Changes when the configuration changes, so a cached answer from an
    older version is not reused."""
    value = os.environ.get(ENV)
    if value is not None and value.strip().startswith("{"):
        return ("inline", value)
    file = path()
    if file is None or not file.is_file():
        return None
    stat = file.stat()
    return (str(file), stat.st_mtime_ns, stat.st_size)


def _document(file: Path) -> dict[str, Any]:
    if not file.is_file():
        return {}
    try:
        document = json.loads(file.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{file} is not valid JSON: {error}") from None
    if not isinstance(document, dict):
        raise ValueError(f"{file} does not hold a JSON object.")
    return document


def builtin_lists() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The allow and deny patterns, each empty when unset."""
    file = path()
    if file is None or not_editable():
        return (), ()
    lists = _document(file).get("completions", {}).get("builtin_tools", {})
    return tuple(lists.get("allow", ())), tuple(lists.get("deny", ()))


def set_builtin_lists(allow: tuple[str, ...], deny: tuple[str, ...]) -> str | None:
    """Write the lists into the file, keeping the rest of it. An empty list is
    left out, so an empty allow list allows every tool.

    Returns the file's previous text, or None when it did not exist, for
    ``restore``.
    """
    reason = not_editable()
    file = path()
    if reason or file is None:
        raise ValueError(reason or f"{ENV} names no file.")
    previous = file.read_text() if file.is_file() else None
    document = _document(file)
    completions = document.setdefault("completions", {})
    lists = {name: list(items) for name, items in (("allow", allow), ("deny", deny)) if items}
    if lists:
        completions["builtin_tools"] = lists
    else:
        completions.pop("builtin_tools", None)
        if not completions:
            document.pop("completions")
    if not document:
        # No settings left: the library reads no file the same as an empty one.
        file.unlink(missing_ok=True)
        return previous
    file.write_text(json.dumps(document, indent=2) + "\n")
    return previous


def restore(previous: str | None) -> None:
    """Put the file back as ``set_builtin_lists`` found it."""
    file = path()
    if file is None:
        return
    if previous is None:
        file.unlink(missing_ok=True)
    else:
        file.write_text(previous)


def parse_patterns(text: str) -> tuple[str, ...]:
    """Patterns typed as a list separated by commas or spaces."""
    return tuple(part for part in text.replace(",", " ").split() if part)
