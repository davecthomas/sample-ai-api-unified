"""Whether a capability can run here, and if not, why.

An engine can run when this Python is new enough for its extra and its
provider's credentials are set. A capability can run when it has an engine
that can, and that engine can serve the selected model with this setup.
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


def model_unready(capability_key: str, selector: str, model: str) -> str:
    """Why this setup cannot run ``model``, as a sentence that says what to do,
    or "" when it can. Google serves Veo on Vertex AI only, from regional
    endpoints, so a Veo model needs service-account auth and a region other
    than ``global``."""
    if not (
        capability_key == "videos" and selector == "google-gemini" and model.startswith("veo-")
    ):
        return ""
    default = catalog.engine_for(capability_key, selector).default_model
    if not catalog.google_uses_service_account():
        return (
            f"{model} runs on Vertex AI only. Set GOOGLE_AUTH_METHOD=service_account, "
            f"or pick {default}."
        )
    if os.environ.get("GOOGLE_LOCATION", "").strip().lower() == "global":
        return (
            f"{model} is not served from the global region. Set GOOGLE_LOCATION to "
            f"a region that serves Veo, such as us-central1, or pick {default}."
        )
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
        model, _ = state.resolve_model(capability_key)
        return model_unready(capability_key, selector, model)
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
