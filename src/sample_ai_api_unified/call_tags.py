"""Caller tags the app adds to every library call: a customer ID and a project.

Each tag has a list of values set on the Middleware screen and a current
value picked in the sidebar. While a value is picked, every library call the
app makes runs inside the library's ``observability_tags`` block (library
4.11), so each event the call logs, cost events included, carries
``tag_customer_id`` and ``tag_project_name``. The Observability screen filters the
log and totals the spend by either tag, or both.

The values live in ``.env``: ``SAMPLE_CUSTOMER_IDS`` and ``SAMPLE_PROJECTS``
hold the lists, ``SAMPLE_CUSTOMER_ID`` and ``SAMPLE_PROJECT`` the picks.
"""

from __future__ import annotations

import contextvars
import inspect
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping

from . import envfile


@dataclass(frozen=True)
class TagSpec:
    tag: str  # the library tag name; events carry it as tag_<tag>
    label: str  # what the UI calls it
    plural: str
    list_env: str
    current_env: str
    defaults: tuple[str, ...]


CUSTOMER = TagSpec(
    tag="customer_id",
    label="customer",
    plural="customer IDs",
    list_env="SAMPLE_CUSTOMER_IDS",
    current_env="SAMPLE_CUSTOMER_ID",
    defaults=("cus_acme", "cus_globex"),
)
PROJECT = TagSpec(
    tag="project_name",
    label="project",
    plural="project names",
    list_env="SAMPLE_PROJECTS",
    current_env="SAMPLE_PROJECT",
    defaults=("support-bot", "doc-search"),
)
SPECS: tuple[TagSpec, ...] = (CUSTOMER, PROJECT)


def supported() -> bool:
    """True when the installed library has ``observability_tags`` (4.11)."""
    try:
        from ai_api_unified.middleware import observability_tags  # noqa: F401
    except ImportError:
        return False
    return True


# ── configured values ────────────────────────────────────────────────


def parse_values(raw: str) -> tuple[str, ...]:
    """Comma-separated values, trimmed, blanks and repeats dropped."""
    seen: list[str] = []
    for part in raw.split(","):
        value = part.strip()
        if value and value not in seen:
            seen.append(value)
    return tuple(seen)


def values(spec: TagSpec) -> tuple[str, ...]:
    """The configured values; the two mock defaults until the user sets a list."""
    raw = os.environ.get(spec.list_env)
    if raw is None:
        return spec.defaults
    return parse_values(raw)


def check_value(spec: TagSpec, value: str) -> str | None:
    """Why the library would refuse ``value`` for this tag, or None."""
    from ai_api_unified.middleware import AiObservabilityTagError, validate_observability_tags

    try:
        validate_observability_tags({spec.tag: value})
    except AiObservabilityTagError as error:
        return str(error)
    return None


def save_values(spec: TagSpec, new_values: tuple[str, ...]) -> None:
    """Persist the list, and clear the pick when it is no longer listed."""
    updates = {spec.list_env: ",".join(new_values)}
    picked = os.environ.get(spec.current_env, "").strip()
    if picked and picked not in new_values:
        updates[spec.current_env] = ""
    envfile.set_env_values(updates)


def current(spec: TagSpec) -> str | None:
    """The picked value, or None when nothing (or an unlisted value) is picked."""
    value = os.environ.get(spec.current_env, "").strip()
    return value if value and value in values(spec) else None


def select(spec: TagSpec, value: str | None) -> None:
    envfile.set_env_values({spec.current_env: value or ""})


def current_tags() -> dict[str, str]:
    """The picked values as library tags, such as ``{"customer_id": "cus_acme"}``."""
    return {spec.tag: value for spec in SPECS if (value := current(spec))}


# ── applying the tags to library calls ───────────────────────────────


@contextmanager
def tagged(tags: Mapping[str, str]) -> Iterator[None]:
    """Run the block inside ``observability_tags(tags)``; a no-op without tags."""
    if not tags or not supported():
        yield
        return
    from ai_api_unified.middleware import observability_tags

    with observability_tags(dict(tags)):
        yield


def bind(work: Any) -> Any:
    """``work`` wrapped to run with the tags picked now.

    The tags are read when the user starts the action, not when the worker
    runs, so changing the pick mid-call does not relabel it. ``work`` is what
    Textual's ``run_worker`` takes: a coroutine, an async function, or a plain
    function run on a thread.
    """
    tags = current_tags()
    if not tags:
        return work
    if inspect.isawaitable(work):

        async def run_awaitable() -> Any:
            with tagged(tags):
                return await work

        return run_awaitable()
    if inspect.iscoroutinefunction(work):

        async def run_async() -> Any:
            with tagged(tags):
                return await work()

        return run_async
    if callable(work):

        def run_sync() -> Any:
            with tagged(tags):
                return work()

        return run_sync
    return work


def set_context(
    *,
    caller_id: str | None = None,
    session_id: str | None = None,
    workflow_id: str | None = None,
    tags: Mapping[str, str] | None = None,
) -> contextvars.Token:
    """``set_observability_context`` that keeps the tags already in context.

    The library's call replaces the whole context, which would drop the
    customer and project tags a screen's own context is set inside of.
    """
    from ai_api_unified.middleware import get_observability_context, set_observability_context

    inherited = dict(get_observability_context().tags)
    return set_observability_context(
        caller_id=caller_id,
        session_id=session_id,
        workflow_id=workflow_id,
        tags={**inherited, **dict(tags or {})},
    )


@contextmanager
def observed(
    *,
    workflow_id: str,
    tags: Mapping[str, str] | None = None,
    caller_id: str = "sample-app",
    session_id: str = "tui",
) -> Iterator[None]:
    """The observability context for the calls inside the block.

    It keeps the customer and project tags already in context, and restores
    the previous context on the way out, so a worker thread that runs another
    call later does not carry this one's workflow and tags onto it.
    """
    from ai_api_unified.middleware import reset_observability_context

    token = set_context(
        caller_id=caller_id, session_id=session_id, workflow_id=workflow_id, tags=tags
    )
    try:
        yield
    finally:
        reset_observability_context(token)


def propagate(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` run in a copy of this thread's context, for a thread pool.

    A pool thread starts with an empty context, so without this the calls it
    makes would lose the tags. Each run gets its own copy, since one context
    cannot be entered by two threads at once.
    """
    context = contextvars.copy_context()

    def run(*args: Any, **kwargs: Any) -> Any:
        return context.copy().run(fn, *args, **kwargs)

    return run
