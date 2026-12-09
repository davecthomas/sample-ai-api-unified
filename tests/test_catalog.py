"""Catalog integrity: engines, providers, and env keys stay consistent."""

from sample_ai_api_unified import catalog

# Engine selector strings accepted by the library's provider registry (4.10.0).
VALID_SELECTORS = {
    "completions": {
        "openai",
        "openai-responses",
        "openai-compatible",
        "azure-openai",
        "claude",
        "google-gemini",
        "bedrock",
        "llama",
        "anthropic",
        "mistral",
        "nova",
        "cohere",
        "ai21",
        "rerank",
        "canvas",
    },
    "embeddings": {"openai", "titan", "google-gemini", "voyage"},
    "images": {"openai", "bedrock", "nova", "nova-canvas", "google-gemini"},
    "videos": {"openai", "google-gemini", "bedrock", "nova", "nova-reel"},
    "voice": {"openai", "google", "azure", "elevenlabs"},
    "speech_to_speech": {"nova-sonic", "openai-realtime"},
    "classification": {
        "openai-decisions",
        "google-gemini-decisions",
        "jev",
        "openai",
        "openai-responses",
        "openai-compatible",
        "claude",
        "google-gemini",
        "bedrock",
        "anthropic",
    },
}


def test_every_engine_selector_is_registry_valid():
    for key, capability in catalog.CAPABILITIES.items():
        for engine in capability.engines:
            assert (
                engine.selector in VALID_SELECTORS[key]
            ), f"{engine.selector} is not a valid {key} selector"


def test_every_engine_maps_to_a_known_provider():
    for capability in catalog.CAPABILITIES.values():
        for engine in capability.engines:
            assert engine.provider in catalog.PROVIDERS


def test_default_models_are_listed():
    for capability in catalog.CAPABILITIES.values():
        for engine in capability.engines:
            if engine.default_model:
                assert engine.default_model in engine.models


def test_missing_keys_detection(monkeypatch):
    provider = catalog.PROVIDERS["openai"]
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert [key.name for key in catalog.missing_keys(provider)] == ["OPENAI_API_KEY"]
    assert not catalog.provider_configured(provider)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert catalog.provider_configured(provider)


def test_optional_keys_do_not_block_configuration(monkeypatch):
    provider = catalog.PROVIDERS["aws"]
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    assert catalog.provider_configured(provider)


def _clear_google_env(monkeypatch):
    for name in (
        "GOOGLE_GEMINI_API_KEY",
        "GOOGLE_AUTH_METHOD",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_google_api_key_mode_requires_api_key(monkeypatch):
    provider = catalog.PROVIDERS["google"]
    _clear_google_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    assert [k.name for k in catalog.missing_keys(provider)] == ["GOOGLE_GEMINI_API_KEY"]
    assert not catalog.provider_configured(provider)

    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "AIza-test")
    assert catalog.provider_configured(provider)


def test_google_service_account_mode_uses_credentials_file(monkeypatch, tmp_path):
    provider = catalog.PROVIDERS["google"]
    _clear_google_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")

    # No API key set at all, but a real credentials file → configured.
    creds = tmp_path / "sa.json"
    creds.write_text("{}")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(creds))
    assert catalog.provider_configured(provider)
    assert catalog.missing_keys(provider) == []


def test_google_service_account_missing_or_dangling_credentials(monkeypatch, tmp_path):
    provider = catalog.PROVIDERS["google"]
    _clear_google_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")

    # Unset credentials → not configured.
    assert [k.name for k in catalog.missing_keys(provider)] == ["GOOGLE_APPLICATION_CREDENTIALS"]

    # A path that does not exist is also treated as missing.
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "absent.json"))
    assert not catalog.provider_configured(provider)


def test_required_env_keys_switch_on_auth_method(monkeypatch):
    provider = catalog.PROVIDERS["google"]
    _clear_google_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    assert catalog.required_env_keys(provider) == provider.env_keys

    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    assert catalog.required_env_keys(provider) == catalog.GOOGLE_SERVICE_ACCOUNT_KEYS


def test_provider_for_engine():
    provider = catalog.provider_for_engine("completions", "anthropic")
    assert provider is not None and provider.key == "aws"
    assert catalog.provider_for_engine("completions", "not-a-real-engine") is None


def test_no_chatgpt_ui_labels_in_model_lists():
    openai_engine = catalog.engine_for("completions", "openai")
    assert "o4-mini-high" not in openai_engine.models


def test_bedrock_llama_ids_use_inference_profile_prefix():
    llama = catalog.engine_for("completions", "llama")
    assert all(model.startswith("us.meta.") for model in llama.models)


def test_gateway_engine_uses_openai_compatible_settings(monkeypatch):
    """The gateway route is the library's openai-compatible engine pointed at
    ai-api-unified-http, so its keys are that engine's settings."""
    provider = catalog.provider_for_engine("completions", "openai-compatible")
    assert provider is catalog.PROVIDERS["gateway"]
    names = [key.name for key in provider.env_keys]
    assert names == ["OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"]
    base_url = provider.env_keys[0]
    assert not base_url.secret and base_url.default == catalog.GATEWAY_LOCAL_BASE_URL

    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    assert not catalog.provider_configured(provider)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", catalog.GATEWAY_LOCAL_BASE_URL)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "local-dev-key")
    assert catalog.provider_configured(provider)


def test_gateway_models_are_bare_engine_ids():
    """The gateway lists every engine as a bare id in /openai/v1/models; the
    library's model check refuses an id the list lacks."""
    gateway = catalog.engine_for("completions", "openai-compatible")
    completions_selectors = VALID_SELECTORS["completions"]
    assert gateway.models and all(model in completions_selectors for model in gateway.models)


def test_pricing_provider_maps_catalog_keys():
    assert catalog.pricing_provider("aws") == "bedrock"
    assert catalog.pricing_provider("google") == "google"
    assert catalog.pricing_provider("gateway") is None


def test_aws_profile_replaces_static_keys(monkeypatch):
    provider = catalog.PROVIDERS["aws"]
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    assert not catalog.provider_configured(provider)

    monkeypatch.setenv("AWS_PROFILE", "ai-api-unified")
    assert catalog.required_env_keys(provider) == catalog.AWS_PROFILE_KEYS
    assert catalog.provider_configured(provider)
