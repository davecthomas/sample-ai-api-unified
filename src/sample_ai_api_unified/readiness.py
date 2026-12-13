"""Whether a capability can run here, and if not, why.

An engine can run when this Python is new enough for its extra and its
provider's credentials are set. A capability can run when it has an engine
that can.
"""

from __future__ import annotations

import os
import sys

from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.ai_provider_registry import get_ai_provider_spec

from . import catalog, state

#: Engines that read GOOGLE_GEMINI_API_KEY even under service-account auth,
#: because Vertex AI does not serve them.
GEMINI_API_KEY_ONLY: frozenset[str] = frozenset({"google-gemini-decisions"})


def min_python(capability_key: str, selector: str) -> tuple[int, int] | None:
    """The oldest Python the engine's extra installs on, from the library's
    registry; None for an engine the registry does not know."""
    try:
        return get_ai_provider_spec(capability_key, selector).tuple_min_python
    except AiProviderConfigurationError:
        return None


def python_unready(capability_key: str, selector: str) -> str:
    """ "needs Python X.Y" when this Python is too old for the engine, else ""."""
    oldest = min_python(capability_key, selector)
    if oldest is not None and sys.version_info < oldest:
        return f"needs Python {oldest[0]}.{oldest[1]}"
    return ""


def engine_unready(capability_key: str, selector: str) -> str:
    """Why ``selector`` cannot run here, in a few words for a menu, or "" when
    it can."""
    too_old = python_unready(capability_key, selector)
    if too_old:
        return too_old
    if selector in GEMINI_API_KEY_ONLY:
        if os.environ.get("GOOGLE_GEMINI_API_KEY", "").strip():
            return ""
        return "needs GOOGLE_GEMINI_API_KEY"
    provider = catalog.provider_for_engine(capability_key, selector)
    if provider is None:
        return ""  # a custom engine: the library reports what it lacks
    if catalog.missing_keys(provider):
        return f"no {provider.label} credentials"
    return ""


def unready_reason(capability_key: str) -> str:
    """Why the capability cannot run here, as a sentence that says what to do,
    or "" when it can."""
    selector = state.current_engine(capability_key)
    if not selector:
        label = catalog.CAPABILITIES[capability_key].label
        return (
            f"No {label} engine is selected, and none has credentials. "
            "Add them on the Providers screen."
        )
    reason = engine_unready(capability_key, selector)
    if not reason:
        return ""
    if python_unready(capability_key, selector):
        running = f"{sys.version_info.major}.{sys.version_info.minor}"
        return f"{selector} {reason}; this app runs on {running}. Pick another engine."
    provider = catalog.provider_for_engine(capability_key, selector)
    missing = [key.name for key in catalog.missing_keys(provider)] if provider else []
    keys = f" ({', '.join(missing)})" if missing else ""
    return f"{selector}: {reason}{keys}. Add credentials on the Providers screen."


def default_engine(capability_key: str) -> str:
    """The engine to select when none is: the first in the menu that can run
    here, or else the first in the menu, so the user learns what it needs."""
    engines = catalog.CAPABILITIES[capability_key].engines
    for engine in engines:
        if not engine_unready(capability_key, engine.selector):
            return engine.selector
    return engines[0].selector
