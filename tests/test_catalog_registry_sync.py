"""Every catalog engine selector must resolve in the real library registry."""

import pytest

pytest.importorskip("ai_api_unified")

from ai_api_unified.ai_provider_registry import get_ai_provider_spec  # noqa: E402

from sample_ai_api_unified import catalog, state  # noqa: E402


@pytest.mark.parametrize("capability_key", list(catalog.CAPABILITIES))
def test_selectors_resolve_in_library_registry(capability_key):
    if capability_key == "speech_to_speech":
        # Speech-to-speech arrived in library 4.5; CI's PyPI release may predate it.
        pytest.importorskip("ai_api_unified.speech_to_speech")
    capability = catalog.CAPABILITIES[capability_key]
    for engine in capability.engines:
        spec = get_ai_provider_spec(capability_key, engine.selector)
        assert spec is not None, f"{engine.selector!r} is not a registered {capability_key} engine"


def test_catalog_covers_all_registry_voice_engines():
    """Voice is small enough to require exhaustive coverage."""
    catalog_selectors = {e.selector for e in catalog.CAPABILITIES["voice"].engines}
    assert catalog_selectors == {"openai", "google", "azure", "elevenlabs"}


# The model-list sync tests import provider modules that live behind optional
# extras. CI installs the base library only, so each import skips when the
# provider SDK is absent; `make setup-local` installs every extra and runs them.


def test_default_models_match_library_defaults():
    """Spot-check that catalog defaults agree with the library's own defaults."""
    google_module = pytest.importorskip("ai_api_unified.videos.ai_google_gemini_videos")
    openai_module = pytest.importorskip("ai_api_unified.videos.ai_openai_videos")

    google_videos = catalog.engine_for("videos", "google-gemini")
    assert google_videos.default_model == google_module.AIGoogleGeminiVideos.DEFAULT_VIDEO_MODEL
    # OpenAI retired every Sora model (2026-09-24), so the catalog offers only
    # the library's OpenAI video models that are still live: none today. When
    # the library lists a live one, this fails until the catalog adds it.
    openai_videos = catalog.engine_for("videos", "openai")
    supported = openai_module.AIOpenAIVideos.SUPPORTED_VIDEO_MODELS
    live = [model for model in supported if not state.is_retired("videos", "openai", model)]
    assert set(openai_videos.models) == set(live)
    expected_default = openai_module.AIOpenAIVideos.DEFAULT_VIDEO_MODEL if live else ""
    assert openai_videos.default_model == expected_default


def test_claude_completions_models_match_library_specs():
    module = pytest.importorskip("ai_api_unified.completions.ai_anthropic_completions")
    cls = module.AiAnthropicCompletions
    claude = catalog.engine_for("completions", "claude")
    assert claude.default_model == cls.DEFAULT_COMPLETIONS_MODEL
    # The capabilities context-window map is the library's authoritative
    # Claude model enumeration.
    caps_cls = module.AICompletionsCapabilitiesAnthropic
    assert set(claude.models) == set(caps_cls.DICT_ANTHROPIC_CONTEXT_WINDOWS)


def test_gemini_completions_models_match_library_specs():
    module = pytest.importorskip("ai_api_unified.completions.ai_google_gemini_completions")
    gemini = catalog.engine_for("completions", "google-gemini")
    assert set(gemini.models) == set(module.GEMINI_MODEL_SPECS)
    assert gemini.default_model == module.DEFAULT_COMPLETIONS_MODEL


def test_openai_completions_models_match_pricing_registry():
    """OpenAI has no model list class; the pricing registry's live chat models
    are the library's enumeration."""
    module = pytest.importorskip("ai_api_unified.completions.ai_openai_completions")
    from ai_api_unified.pricing.pricing_registry import DICT_MODEL_INFO

    # gpt-realtime-* models are speech-to-speech, priced from library 4.7.0.
    not_chat = (
        "gpt-image",
        "dall-e",
        "sora",
        "text-embedding",
        "gpt-realtime",
        "decisions/",
    )
    live = {
        model
        for (provider, model), info in DICT_MODEL_INFO.items()
        if provider == "openai"
        and info.status.value != "retired"
        and not model.startswith(not_chat)
    }
    assert set(catalog.OPENAI_COMPLETIONS_MODELS) == live
    for selector in ("openai", "openai-responses"):
        engine = catalog.engine_for("completions", selector)
        assert engine.models == catalog.OPENAI_COMPLETIONS_MODELS
        assert engine.default_model == module.AiOpenAICompletions.DEFAULT_COMPLETIONS_MODEL


def test_bedrock_catalog_covers_priced_bedrock_models():
    """Every live Bedrock model the pricing registry knows is in a Bedrock
    completions engine's menu, or the speech-to-speech menu for Nova Sonic.
    Titan embeddings are priced there too but are not offered as models."""
    from ai_api_unified.pricing.pricing_registry import DICT_MODEL_INFO

    priced = {
        model
        for (provider, model), info in DICT_MODEL_INFO.items()
        if provider == "bedrock"
        and info.status.value != "retired"
        and not model.startswith("amazon.titan-embed")
    }
    offered = {
        model
        for selector in ("bedrock", "nova", "anthropic")
        for model in catalog.engine_for("completions", selector).models
    } | set(catalog.engine_for("speech_to_speech", "nova-sonic").models)
    assert priced <= offered, sorted(priced - offered)


def test_google_image_models_match_library_list():
    module = pytest.importorskip("ai_api_unified.images.ai_google_gemini_images")
    google = catalog.engine_for("images", "google-gemini")
    assert set(google.models) == set(module.AIGoogleGeminiImages.SUPPORTED_IMAGE_MODELS)
    assert google.default_model == module.AIGoogleGeminiImages.DEFAULT_IMAGE_MODEL


def test_openai_image_models_match_library_list():
    module = pytest.importorskip("ai_api_unified.images.ai_openai_images")
    openai_images = catalog.engine_for("images", "openai")
    assert set(openai_images.models) == set(module.AIOpenAIImages.SUPPORTED_IMAGE_MODELS)
    assert openai_images.default_model == module.AIOpenAIImages.DEFAULT_IMAGE_MODEL


@pytest.mark.parametrize("capability_key", list(catalog.CAPABILITIES))
def test_no_catalog_model_is_retired(capability_key):
    """A retired model fails fast in the library, so no menu may offer one."""
    for engine in catalog.CAPABILITIES[capability_key].engines:
        for model in engine.models:
            assert not state.is_retired(
                capability_key, engine.selector, model
            ), f"{engine.selector}:{model} is retired in the installed library"


def test_nova_sonic_models_match_library():
    module = pytest.importorskip("ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech")
    sonic = catalog.engine_for("speech_to_speech", "nova-sonic")
    supported = module.AINovaSonicSpeechToSpeech.SUPPORTED_SPEECH_TO_SPEECH_MODELS
    assert set(sonic.models) == set(supported)
    assert sonic.default_model == module.DEFAULT_NOVA_SONIC_MODEL
