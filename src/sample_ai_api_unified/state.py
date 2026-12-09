"""Runtime engine/model selection.

The library resolves engines and models from the environment on every factory
call, so switching providers is: update os.environ (and .env so the choice
persists), then let the next factory call pick it up.
"""

from __future__ import annotations

import contextlib
import os

from . import catalog, envfile


@contextlib.contextmanager
def temp_env(**overrides: str):
    """Apply env-var overrides for the duration of a call, then restore them.

    Used to run a Google call that needs api-key auth (e.g. video download via
    the Files API, or multimodal media embeddings) under a temporary config
    without persisting anything to ``.env``, so a cancelled or failed call never
    changes the user's saved defaults. The library reads these from the
    environment on each factory call. (Single-user app: the override is
    process-global for the call's duration, which is fine here.)
    """
    previous = {name: os.environ.get(name) for name in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def current_engine(capability_key: str) -> str:
    return os.environ.get(catalog.CAPABILITIES[capability_key].engine_env, "")


def current_model(capability_key: str) -> str:
    # DEFAULT_GEMINI_TTS_MODEL only applies to the google voice engine; showing
    # it as the model for openai/azure/elevenlabs voice would be misleading.
    if capability_key == "voice" and current_engine("voice") != "google":
        return ""
    return os.environ.get(catalog.CAPABILITIES[capability_key].model_env, "")


def set_engine(capability_key: str, selector: str, model: str = "") -> None:
    capability = catalog.CAPABILITIES[capability_key]
    values = {capability.engine_env: selector}
    engine = catalog.engine_for(capability_key, selector)
    chosen_model = model or (engine.default_model if engine else "")
    if chosen_model:
        values[capability.model_env] = chosen_model
    envfile.set_env_values(values)


def set_model(capability_key: str, model: str) -> None:
    envfile.set_env_values({catalog.CAPABILITIES[capability_key].model_env: model})


# Models known to 404 on the path the app actually calls. Library 2.28 retired
# Imagen 4 and the Gemini image previews in favor of the GA Gemini image models.
# Google video runs
# through the Developer (api-key) client, whose catalog is the veo-3.1 preview
# family; these Vertex-only names are not served there. A persisted value here
# (e.g. written by an older build of this app) is healed to the engine default;
# any other value the user set is left alone so the custom-model escape hatch
# (ADR-0002) keeps working.
UNAVAILABLE_MODELS: frozenset[str] = frozenset(
    {
        "veo-3.0-generate-001",
        "veo-3.0-fast-generate-001",
        "veo-2.0-generate-001",
        "imagen-4.0-generate-001",
        "imagen-4.0-fast-generate-001",
        "imagen-4.0-ultra-generate-001",
        "gemini-3-pro-image-preview",
        "gemini-3.1-flash-image-preview",
    }
)


def is_retired(capability_key: str, selector: str, model: str) -> bool:
    """True when the installed library's pricing registry lists the model as
    retired for this engine's provider.

    A retired model fails fast in the library (or 404s at the provider), so a
    value an older build of the app persisted (gpt-image-1, o4-mini, an Imagen
    model) is healed like the names in UNAVAILABLE_MODELS. Deprecated models
    still run until their shutdown date and are left alone.
    """
    provider = catalog.provider_for_engine(capability_key, selector)
    registry_provider = catalog.pricing_provider(provider.key) if provider else None
    if registry_provider is None or not model:
        return False
    try:
        from ai_api_unified.pricing import get_model_info
    except ImportError:
        return False
    info = get_model_info(registry_provider, model)
    return info is not None and info.status.value == "retired"


def resolve_model(capability_key: str) -> tuple[str, bool]:
    """Resolve the model to use for the current engine without writing anything.

    Returns ``(model, needs_persist)``. The library reads the model from the
    environment on every factory call and falls back to its own default when the
    variable is unset — and that default can be a model that no longer runs. So
    when the persisted model is unset, known-unavailable, or retired, resolve to
    the engine's default and flag that it should be persisted. Custom engines
    and user-chosen custom models are left as-is.
    """
    selector = current_engine(capability_key)
    if not selector:
        return "", False
    engine = catalog.engine_for(capability_key, selector)
    if engine is None or not engine.default_model:
        return current_model(capability_key), False  # custom/unknown engine
    model = current_model(capability_key)
    if (not model or _unusable(capability_key, selector, model)) and model != engine.default_model:
        return engine.default_model, True
    return model, False


def _unusable(capability_key: str, selector: str, model: str) -> bool:
    return model in UNAVAILABLE_MODELS or is_retired(capability_key, selector, model)


def heal_retired_model(capability_key: str) -> tuple[str, str] | None:
    """Replace a persisted model that no longer runs with the engine default.

    Returns ``(old, new)`` when it replaced one, else None. An unset model is
    left for the library to default, and custom engines are never touched.
    Every screen's readiness gate calls this before a provider call, so a
    model the provider has shut down is swapped for a working one instead of
    failing.
    """
    selector = current_engine(capability_key)
    engine = catalog.engine_for(capability_key, selector) if selector else None
    if engine is None or not engine.default_model:
        return None
    model = current_model(capability_key)
    if not model or model == engine.default_model:
        return None
    if not _unusable(capability_key, selector, model):
        return None
    set_model(capability_key, engine.default_model)
    return model, engine.default_model


def ensure_supported_model(capability_key: str) -> str:
    """Resolve the model for the current engine, persisting a heal if needed.

    Call this before a factory call so the library never falls back to its own
    (possibly 404) default. For read-only display use ``resolve_model``.
    """
    model, needs_persist = resolve_model(capability_key)
    if needs_persist:
        set_model(capability_key, model)
    return model


def capability_ready(capability_key: str) -> bool:
    """True when an engine is selected and its provider has credentials.

    Non-interactive: onboarding happens on the Providers screen.
    """
    selector = current_engine(capability_key)
    if not selector:
        return False
    provider = catalog.provider_for_engine(capability_key, selector)
    if provider is None:
        return True  # custom selector; let the library validate it
    return catalog.provider_configured(provider)
