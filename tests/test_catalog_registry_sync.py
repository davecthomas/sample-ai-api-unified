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
#
# A menu offers every active model the library lists. It may drop a deprecated
# one before its shutdown date, and never offers a retired one.


def _status(provider: str, model: str) -> str:
    """The pricing registry's lifecycle status for a model; "active" for one
    the registry does not list."""
    from ai_api_unified.pricing import get_model_info

    info = get_model_info(provider, model)
    return info.status.value if info is not None else "active"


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
    specs = set(module.GEMINI_MODEL_SPECS)
    active = {model for model in specs if _status("google", model) == "active"}
    assert active <= set(gemini.models) <= specs, sorted(active ^ set(gemini.models))
    assert gemini.default_model == module.DEFAULT_COMPLETIONS_MODEL


def test_openai_completions_models_match_pricing_registry():
    """OpenAI has no model list class; the pricing registry's chat models are
    the library's enumeration."""
    module = pytest.importorskip("ai_api_unified.completions.ai_openai_completions")
    from ai_api_unified.pricing.pricing_registry import DICT_MODEL_INFO

    # Priced OpenAI models that are not chat models: images, video,
    # embeddings, speech-to-speech, text-to-speech, and classifiers.
    not_chat = (
        "gpt-image",
        "dall-e",
        "sora",
        "text-embedding",
        "gpt-realtime",
        "tts-",
        "gpt-4o-mini-tts",
        "decisions/",
    )
    chat = {
        model: info.status.value
        for (provider, model), info in DICT_MODEL_INFO.items()
        if provider == "openai" and not model.startswith(not_chat)
    }
    active = {model for model, status in chat.items() if status == "active"}
    live = {model for model, status in chat.items() if status != "retired"}
    offered = set(catalog.OPENAI_COMPLETIONS_MODELS)
    assert active <= offered <= live, sorted((active - offered) | (offered - live))
    for selector in ("openai", "openai-responses"):
        engine = catalog.engine_for("completions", selector)
        assert engine.models == catalog.OPENAI_COMPLETIONS_MODELS
        assert engine.default_model == module.AiOpenAICompletions.DEFAULT_COMPLETIONS_MODEL


def test_bedrock_catalog_covers_priced_bedrock_models():
    """Every active Bedrock model the pricing registry knows is in a Bedrock
    completions engine's menu, or the speech-to-speech menu for Nova Sonic.
    Titan embeddings are priced there too but are not offered as models."""
    from ai_api_unified.pricing.pricing_registry import DICT_MODEL_INFO

    priced = {
        model
        for (provider, model), info in DICT_MODEL_INFO.items()
        if provider == "bedrock"
        and info.status.value == "active"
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


def test_openai_realtime_menu_offers_the_active_library_models():
    module = pytest.importorskip("ai_api_unified.speech_to_speech.ai_openai_speech_to_speech")
    from ai_api_unified.pricing.pricing_registry import DICT_MODEL_INFO

    realtime = catalog.engine_for("speech_to_speech", "openai-realtime")
    supported = module.AIOpenAIRealtimeSpeechToSpeech.SUPPORTED_SPEECH_TO_SPEECH_MODELS
    active = {
        model for model in supported if DICT_MODEL_INFO[("openai", model)].status.value == "active"
    }
    assert set(realtime.models) == active
    assert realtime.models[0] == realtime.default_model == module.DEFAULT_OPENAI_REALTIME_MODEL


def test_every_speech_to_speech_engine_is_offered():
    pytest.importorskip("ai_api_unified.speech_to_speech")
    from ai_api_unified.ai_provider_registry import DICT_TUPLE_AI_PROVIDER_REGISTRY

    registered = {
        engine
        for capability, engine in DICT_TUPLE_AI_PROVIDER_REGISTRY
        if capability == "speech_to_speech"
    }
    offered = {engine.selector for engine in catalog.CAPABILITIES["speech_to_speech"].engines}
    assert offered == registered


# ── classification ───────────────────────────────────────────────────


def test_classification_engines_match_the_registry():
    from ai_api_unified.ai_provider_registry import DICT_TUPLE_AI_PROVIDER_REGISTRY

    registered = {
        engine
        for capability, engine in DICT_TUPLE_AI_PROVIDER_REGISTRY
        if capability == "classification"
    }
    offered = {engine.selector for engine in catalog.CAPABILITIES["classification"].engines}
    # The Bedrock-Claude engine classifies only through structured output,
    # which the library enables there for Claude 4.5/4.6 and not the Claude 5
    # models the app offers, so the menu leaves it out.
    assert registered - offered == {"anthropic"}
    assert offered <= registered


def test_decisions_and_jev_models_match_library():
    openai_module = pytest.importorskip(
        "ai_api_unified.classification.ai_openai_decisions_classifier"
    )
    gemini_module = pytest.importorskip(
        "ai_api_unified.classification.ai_google_gemini_decisions_classifier"
    )
    jev_module = pytest.importorskip("ai_api_unified.classification.ai_typesafe_jev_classifier")
    for selector, models, default in (
        (
            "openai-decisions",
            openai_module.FROZENSET_DECISIONS_MODELS,
            openai_module.DECISIONS_DEFAULT_MODEL,
        ),
        (
            "google-gemini-decisions",
            gemini_module.FROZENSET_GEMINI_DECISIONS_MODELS,
            gemini_module.GEMINI_DECISIONS_DEFAULT_MODEL,
        ),
        ("jev", jev_module.TUPLE_JEV_MODELS, jev_module.JEV_DEFAULT_MODEL),
    ):
        engine = catalog.engine_for("classification", selector)
        assert set(engine.models) == set(models), selector
        assert engine.default_model == default, selector


def test_structured_output_classifier_models_are_library_models():
    claude_module = pytest.importorskip("ai_api_unified.completions.ai_anthropic_completions")
    gemini_module = pytest.importorskip("ai_api_unified.completions.ai_google_gemini_completions")
    bedrock_module = pytest.importorskip("ai_api_unified.completions.ai_bedrock_completions")
    claude_models = claude_module.AICompletionsCapabilitiesAnthropic.DICT_ANTHROPIC_CONTEXT_WINDOWS
    assert set(catalog.CLAUDE_CLASSIFIER_MODELS) <= set(claude_models)
    assert set(catalog.GEMINI_CLASSIFIER_MODELS) <= set(gemini_module.GEMINI_MODEL_SPECS)
    markers = bedrock_module.AICompletionsCapabilitiesBedrock.TUPLE_STRUCTURED_OUTPUT_MODEL_MARKERS
    for model in catalog.BEDROCK_CLASSIFIER_MODELS:
        assert any(marker in model for marker in markers), f"{model} has no structured output"
    assert set(catalog.BEDROCK_CLASSIFIER_MODELS) <= set(
        catalog.engine_for("completions", "bedrock").models
    )


def test_classifier_menus_lead_with_active_models():
    """The curated classifier menus and every engine default avoid deprecated models."""
    from ai_api_unified.pricing import get_model_info

    def deprecated(selector: str, model: str) -> bool:
        provider = catalog.provider_for_engine("classification", selector)
        registry = catalog.pricing_provider(provider.key) if provider else None
        info = get_model_info(registry, model) if registry else None
        return info is not None and info.status.value == "deprecated"

    for engine in catalog.CAPABILITIES["classification"].engines:
        assert not deprecated(engine.selector, engine.default_model), engine.selector
        if engine.selector in ("claude", "google-gemini", "bedrock"):
            for model in engine.models:
                assert not deprecated(engine.selector, model), f"{engine.selector}:{model}"


def test_google_voice_models_include_the_library_defaults():
    module = pytest.importorskip("ai_api_unified.voice.ai_voice_google")
    google = catalog.engine_for("voice", "google")
    cls = module.AIVoiceGoogle
    assert set(cls.TUPLE_GENERATE_CONTENT_TTS_MODELS) <= set(google.models)
    assert google.models[0] == cls.DEFAULT_TTS_MODEL
