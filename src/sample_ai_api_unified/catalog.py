"""Static catalog of capabilities, engines, models, and provider credentials.

Engine selector strings and model lists mirror the ai-api-unified provider
registry (src/ai_api_unified/ai_provider_registry.py). Users can always type a
custom model name, so these lists are conveniences rather than gates.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EnvKey:
    name: str
    secret: bool = True
    optional: bool = False
    default: str = ""
    # When set, the value must name an existing file (e.g. a service-account
    # JSON), not just be non-empty.
    must_be_file: bool = False


# Where `make serve` in the ai-api-unified-http checkout listens. The library
# accepts plain http only for localhost; a remote gateway needs https.
GATEWAY_LOCAL_BASE_URL = "http://localhost:8080/openai/v1"


@dataclass(frozen=True)
class Provider:
    key: str
    label: str
    env_keys: tuple[EnvKey, ...]
    key_url: str
    note: str = ""


PROVIDERS: dict[str, Provider] = {
    "openai": Provider(
        key="openai",
        label="OpenAI",
        env_keys=(EnvKey("OPENAI_API_KEY"),),
        key_url="https://platform.openai.com/api-keys",
    ),
    "anthropic": Provider(
        key="anthropic",
        label="Anthropic",
        env_keys=(EnvKey("ANTHROPIC_API_KEY"),),
        key_url="https://console.anthropic.com/settings/keys",
    ),
    "google": Provider(
        key="google",
        label="Google Gemini",
        env_keys=(
            EnvKey("GOOGLE_GEMINI_API_KEY"),
            EnvKey("GOOGLE_AUTH_METHOD", secret=False, optional=True, default="api_key"),
        ),
        key_url="https://aistudio.google.com/apikey",
    ),
    "aws": Provider(
        key="aws",
        label="AWS Bedrock",
        env_keys=(
            EnvKey("AWS_ACCESS_KEY_ID", secret=False),
            EnvKey("AWS_SECRET_ACCESS_KEY"),
            EnvKey("AWS_SESSION_TOKEN", optional=True),
            EnvKey("AWS_REGION", secret=False, optional=True, default="us-east-1"),
        ),
        key_url="https://console.aws.amazon.com/iam/home#/security_credentials",
        note="Session tokens expire; refresh them if Bedrock calls start failing.",
    ),
    "azure": Provider(
        key="azure",
        label="Azure Speech",
        env_keys=(
            EnvKey("MICROSOFT_COGNITIVE_SERVICES_API_KEY"),
            EnvKey("MICROSOFT_COGNITIVE_SERVICES_REGION", secret=False),
        ),
        key_url="https://portal.azure.com/#view/Microsoft_Azure_ProjectOxford/CognitiveServicesHub/~/SpeechServices",
    ),
    "typesafe": Provider(
        key="typesafe",
        label="TypeSafe",
        env_keys=(EnvKey("TYPESAFE_API_KEY"),),
        key_url="https://typesafe.ai",
        note="Serves the Jev classifier.",
    ),
    "elevenlabs": Provider(
        key="elevenlabs",
        label="ElevenLabs",
        env_keys=(EnvKey("ELEVEN_LABS_API_KEY"),),
        key_url="https://elevenlabs.io/app/settings/api-keys",
    ),
    # ai-api-unified-http serves OpenAI's chat API at /openai/v1, so the
    # library's openai-compatible engine reaches it with a base URL and the
    # gateway's own key. The gateway holds the provider keys.
    "gateway": Provider(
        key="gateway",
        label="ai-api-unified-http gateway",
        env_keys=(
            EnvKey("OPENAI_COMPATIBLE_BASE_URL", secret=False, default=GATEWAY_LOCAL_BASE_URL),
            EnvKey("OPENAI_COMPATIBLE_API_KEY"),
        ),
        key_url="https://github.com/davecthomas/ai-api-unified-http#authentication",
        note=(
            "Run `make serve` in ai-api-unified-http for a local gateway at "
            f"{GATEWAY_LOCAL_BASE_URL} with the key local-dev-key."
        ),
    ),
}

# The catalog's provider keys, as the library's pricing registry names them.
# The gateway has no entry: the model it runs is chosen on the gateway side.
_PRICING_PROVIDERS: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google",
    "aws": "bedrock",
    "typesafe": "typesafe",
}


def pricing_provider(provider_key: str) -> str | None:
    """The pricing registry's provider name for a catalog provider, or None."""
    return _PRICING_PROVIDERS.get(provider_key)


@dataclass(frozen=True)
class Engine:
    selector: str
    provider: str
    models: tuple[str, ...] = ()
    default_model: str = ""
    note: str = ""


# OpenAI Realtime models (library 4.7). gpt-realtime-2 and gpt-realtime are
# deprecated, so the menu leaves them out.
OPENAI_REALTIME_MODELS: tuple[str, ...] = (
    "gpt-realtime-2.1",
    "gpt-realtime-2.1-mini",
    "gpt-realtime-1.5",
)

# Chat Completions and the Responses API serve the same OpenAI models. The
# library lists the deprecated ones until their shutdown dates; retired ones
# (o4-mini, gpt-4.1-nano) are gone and fail fast.
OPENAI_COMPLETIONS_MODELS: tuple[str, ...] = (
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.2",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4o",
    "gpt-4o-mini",
)


# Claude models the classification menu offers. Classification asks one short
# question, so the menu leads with the small, fast models.
CLAUDE_CLASSIFIER_MODELS: tuple[str, ...] = (
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-4-5",
    "claude-sonnet-4-6",
)

# Flash-Lite answers a classification in under a second; 3.8 Flash took 3-20 s
# for the same answers when measured on 2026-12-09.
GEMINI_CLASSIFIER_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
)

# Bedrock classifies through structured output, which AWS offers on these
# families and not on Nova. Bedrock's Claude 5 models are not on the list.
BEDROCK_CLASSIFIER_MODELS: tuple[str, ...] = (
    "us.amazon.ergo-1.0",
    "deepseek.v3.2",
    "qwen.qwen3-32b-v1:0",
    "qwen.qwen3-next-80b-a3b",
    "zai.glm-4.7-flash",
)


@dataclass(frozen=True)
class Capability:
    key: str
    label: str
    engine_env: str
    model_env: str
    engines: tuple[Engine, ...] = field(default=())


CAPABILITIES: dict[str, Capability] = {
    "completions": Capability(
        key="completions",
        label="Completions",
        engine_env="COMPLETIONS_ENGINE",
        model_env="COMPLETIONS_MODEL_NAME",
        engines=(
            Engine(
                "openai",
                "openai",
                OPENAI_COMPLETIONS_MODELS,
                "gpt-5.6-luna",
                note="gpt-6-astra and gpt-6.1-* take tools only on openai-responses",
            ),
            Engine(
                "openai-responses",
                "openai",
                OPENAI_COMPLETIONS_MODELS,
                "gpt-5.6-luna",
                note="OpenAI Responses API (successor to Chat Completions)",
            ),
            Engine(
                "claude",
                "anthropic",
                (
                    "claude-fable-5-2",
                    "claude-opus-5-5",
                    "claude-sonnet-5-5",
                    "claude-haiku-5-5",
                    "claude-fable-5-1",
                    "claude-fable-5",
                    "claude-opus-5",
                    "claude-sonnet-5",
                    "claude-opus-4-8",
                    "claude-opus-4-7",
                    "claude-opus-4-6",
                    "claude-sonnet-4-6",
                    "claude-haiku-4-5",
                ),
                "claude-opus-5",
                note="Native Anthropic Messages API (streams + counts tokens)",
            ),
            Engine(
                "google-gemini",
                "google",
                (
                    "gemini-4-carbon",
                    "gemini-4-argon",
                    "gemini-4-hydrogen",
                    "gemini-3.8-flash",
                    "gemini-3.7-flash",
                    "gemini-3.6-flash",
                    "gemini-3.5-flash",
                    "gemini-3.5-flash-lite",
                    "gemini-3.1-flash-lite",
                    "gemini-3.1-pro-preview",
                    "gemini-2.5-pro",
                    "gemini-2.5-flash",
                    "gemini-2.5-flash-lite",
                ),
                "gemini-3.8-flash",
            ),
            Engine(
                "openai-compatible",
                "gateway",
                # Bare engine ids, each answered by that engine's default model
                # on the gateway. The gateway's /openai/v1/models always lists
                # them, which the library's configured-model check requires.
                ("claude", "google-gemini", "openai", "openai-responses", "bedrock"),
                "claude",
                note="Through the ai-api-unified-http gateway",
            ),
            Engine(
                "bedrock",
                "aws",
                (
                    "us.amazon.ergo-1.0",
                    "global.amazon.ergo-1.0",
                    "us.amazon.nova-2-lite-v1:0",
                    "amazon.nova-micro-v1:0",
                    "amazon.nova-lite-v1:0",
                    "amazon.nova-pro-v1:0",
                    "amazon.nova-premier-v1:0",
                    "deepseek.v3.2",
                    "us.deepseek.r1-v1:0",
                    "qwen.qwen3-next-80b-a3b",
                    "qwen.qwen3-235b-a22b-2507-v1:0",
                    "qwen.qwen3-coder-next",
                    "qwen.qwen3-32b-v1:0",
                    "zai.glm-5",
                    "zai.glm-4.7",
                    "zai.glm-4.7-flash",
                ),
                "amazon.nova-lite-v1:0",  # the library's own Bedrock default
                note="Any Bedrock model: Ergo, Nova, DeepSeek, Qwen, GLM, Claude",
            ),
            Engine(
                "nova",
                "aws",
                (
                    "us.amazon.nova-2-lite-v1:0",
                    "amazon.nova-micro-v1:0",
                    "amazon.nova-lite-v1:0",
                    "amazon.nova-pro-v1:0",
                    "amazon.nova-premier-v1:0",
                ),
                "amazon.nova-lite-v1:0",
                note="Routed through AWS Bedrock",
            ),
            Engine(
                "anthropic",
                "aws",
                (
                    "us.anthropic.claude-fable-5-2",
                    "us.anthropic.claude-fable-5-1",
                    "us.anthropic.claude-opus-5-5",
                    "us.anthropic.claude-sonnet-5-5",
                    "us.anthropic.claude-haiku-5-5",
                    "us.anthropic.claude-opus-5",
                    "us.anthropic.claude-sonnet-5",
                    "us.anthropic.claude-3-5-haiku-20241022-v1:0",
                ),
                "us.anthropic.claude-haiku-5-5",
                note="Claude routed through AWS Bedrock",
            ),
            Engine(
                "llama",
                "aws",
                # us.-prefixed cross-region inference profiles; on-demand
                # invocation of the bare meta.* IDs is rejected in most regions.
                ("us.meta.llama3-1-70b-instruct-v1:0", "us.meta.llama3-1-8b-instruct-v1:0"),
                "us.meta.llama3-1-8b-instruct-v1:0",
                note="Bedrock alias; any Bedrock Llama model ID works",
            ),
            Engine(
                "mistral",
                "aws",
                ("mistral.mistral-large-2402-v1:0", "mistral.mistral-small-2402-v1:0"),
                "mistral.mistral-small-2402-v1:0",
                note="Bedrock alias; any Bedrock Mistral model ID works",
            ),
            Engine(
                "cohere",
                "aws",
                ("cohere.command-r-plus-v1:0", "cohere.command-r-v1:0"),
                "cohere.command-r-v1:0",
                note="Bedrock alias; any Bedrock Cohere model ID works",
            ),
            Engine(
                "ai21",
                "aws",
                # AWS lists the Jamba 1.5 models as legacy, so no default is
                # suggested; enter a current Bedrock AI21 model ID.
                (),
                "",
                note="Bedrock alias; enter a current Bedrock AI21 model ID",
            ),
        ),
    ),
    "embeddings": Capability(
        key="embeddings",
        label="Embeddings",
        engine_env="EMBEDDING_ENGINE",
        model_env="EMBEDDING_MODEL_NAME",
        engines=(
            Engine(
                "openai",
                "openai",
                ("text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"),
                "text-embedding-3-small",
            ),
            Engine(
                "google-gemini",
                "google",
                ("gemini-embedding-001", "gemini-embedding-2"),
                "gemini-embedding-001",
                note="gemini-embedding-2 adds multimodal input",
            ),
            Engine(
                "titan",
                "aws",
                ("amazon.titan-embed-text-v2:0", "amazon.titan-embed-text-v1"),
                "amazon.titan-embed-text-v2:0",
                note="Routed through AWS Bedrock",
            ),
        ),
    ),
    "images": Capability(
        key="images",
        label="Image generation",
        engine_env="IMAGE_ENGINE",
        model_env="IMAGE_MODEL_NAME",
        engines=(
            Engine(
                "openai",
                "openai",
                (
                    "gpt-image-2.6-sunburst",
                    "gpt-image-2.6-flare",
                    "gpt-image-2.5-sunburst",
                    "gpt-image-2.5-flare",
                    "gpt-image-2",
                    "gpt-image-1.5",
                    "gpt-image-1-mini",
                ),
                "gpt-image-2.5-sunburst",
            ),
            Engine(
                "google-gemini",
                "google",
                (
                    "gemini-nano-banana-2.1",
                    "gemini-3.1-flash-image",
                    "gemini-3.1-flash-lite-image",
                    "gemini-3-pro-image",
                    "gemini-2.5-flash-image",
                ),
                "gemini-nano-banana-2.1",
            ),
            Engine(
                "nova-canvas",
                "aws",
                ("amazon.nova-canvas-v1:0",),
                "amazon.nova-canvas-v1:0",
                note="Routed through AWS Bedrock",
            ),
        ),
    ),
    "videos": Capability(
        key="videos",
        label="Video generation",
        engine_env="VIDEO_ENGINE",
        model_env="VIDEO_MODEL_NAME",
        engines=(
            # OpenAI shut Sora down on 2026-09-24 with no replacement, so no
            # model is offered. The engine stays so the menus match the registry.
            Engine("openai", "openai", note="Sora is retired; OpenAI video calls fail"),
            Engine(
                "google-gemini",
                "google",
                (
                    # Video download runs through the google-genai Developer
                    # (api-key) client, whose model catalog is the veo-3.1
                    # preview family. The Vertex-only GA names
                    # (veo-3.0-*/veo-2.0-*) 404 on the Developer API.
                    "veo-3.1-generate-preview",
                    "veo-3.1-fast-generate-preview",
                    "veo-3.1-lite-generate-preview",
                ),
                "veo-3.1-lite-generate-preview",  # the library's own default
            ),
            Engine(
                "nova-reel",
                "aws",
                ("amazon.nova-reel-v1:1",),
                "amazon.nova-reel-v1:1",
                note="Requires BEDROCK_VIDEO_OUTPUT_S3_URI",
            ),
        ),
    ),
    "voice": Capability(
        key="voice",
        label="Voice (TTS / STT)",
        engine_env="AI_VOICE_ENGINE",
        model_env="DEFAULT_GEMINI_TTS_MODEL",
        engines=(
            Engine(
                "openai",
                "openai",
                note="Speaks with gpt-realtime-2.1-mini or gpt-realtime-2.1; transcribes with gpt-transcribe",
            ),
            Engine(
                "google",
                "google",
                # No default_model: selecting the engine must not overwrite a
                # user's DEFAULT_GEMINI_TTS_MODEL; the model submenu still
                # offers these.
                # Library 4.9: the 3.8 models run on the Gemini API; Google
                # retires the other three in 2027, so they are listed last.
                (
                    "gemini-3.8-flash-tts",
                    "gemini-3.8-flash-lite-tts",
                    "gemini-2.5-pro-tts",
                    "gemini-2.5-flash-tts",
                    "gemini-3.1-flash-tts-preview",
                ),
                note="Model set via DEFAULT_GEMINI_TTS_MODEL",
            ),
            Engine("azure", "azure"),
            Engine("elevenlabs", "elevenlabs"),
        ),
    ),
    # A classifier answers one narrow question: which option fits, whether a
    # condition holds, or where the input sits on a scale. The Decisions engines
    # and Jev are built for it and report probabilities; the others classify
    # through a chat model's structured output and give hard answers.
    "classification": Capability(
        key="classification",
        label="Classification",
        engine_env="CLASSIFIER_ENGINE",
        model_env="CLASSIFIER_MODEL_NAME",
        engines=(
            Engine(
                "google-gemini-decisions",
                "google",
                ("gemini-decision-1",),
                "gemini-decision-1",
                note="Gemini Decisions API (API-key auth only)",
            ),
            Engine(
                "openai-decisions",
                "openai",
                ("gpt-6-luna",),
                "gpt-6-luna",
                note="OpenAI Decisions API (public beta)",
            ),
            Engine(
                "jev",
                "typesafe",
                ("jev-latest", "jev-1.14.0", "jev-1.13.0"),
                "jev-latest",
                note="TypeSafe Jev; choice questions only",
            ),
            Engine(
                "claude",
                "anthropic",
                CLAUDE_CLASSIFIER_MODELS,
                "claude-haiku-5-5",
                note="Structured output; hard answers, no probabilities",
            ),
            Engine(
                "google-gemini",
                "google",
                GEMINI_CLASSIFIER_MODELS,
                "gemini-3.5-flash-lite",
                note="Structured output; hard answers, no probabilities",
            ),
            Engine(
                "openai",
                "openai",
                OPENAI_COMPLETIONS_MODELS,
                "gpt-6-luna",
                note="Structured output; hard answers, no probabilities",
            ),
            Engine(
                "openai-responses",
                "openai",
                OPENAI_COMPLETIONS_MODELS,
                "gpt-6-luna",
                note="Structured output over the Responses API",
            ),
            Engine(
                "openai-compatible",
                "gateway",
                ("claude", "google-gemini", "openai", "openai-responses", "bedrock"),
                "claude",
                note="Structured output through the ai-api-unified-http gateway",
            ),
            Engine(
                "bedrock",
                "aws",
                BEDROCK_CLASSIFIER_MODELS,
                "us.amazon.ergo-1.0",
                note="Structured output; Ergo, DeepSeek, Qwen, GLM (Nova cannot classify)",
            ),
        ),
    ),
    # The library has no default speech-to-speech engine: SPEECH_TO_SPEECH_ENGINE
    # must name one, so the screen selects the first engine with credentials
    # on first use.
    "speech_to_speech": Capability(
        key="speech_to_speech",
        label="Speech-to-speech",
        engine_env="SPEECH_TO_SPEECH_ENGINE",
        model_env="SPEECH_TO_SPEECH_MODEL_NAME",
        engines=(
            Engine(
                "nova-sonic",
                "aws",
                ("amazon.nova-2-5-sonic", "amazon.nova-2-sonic-v1:0"),
                "amazon.nova-2-5-sonic",
                # Runs in us-east-1, us-west-2, eu-north-1, and ap-northeast-1 (AWS_REGION).
                note="Amazon Nova Sonic, 8-minute sessions",
            ),
            Engine(
                "openai-realtime",
                "openai",
                OPENAI_REALTIME_MODELS,
                "gpt-realtime-2.1",
                note="OpenAI Realtime, hour-long sessions",
            ),
        ),
    ),
}


def engine_for(capability_key: str, selector: str) -> Engine | None:
    for engine in CAPABILITIES[capability_key].engines:
        if engine.selector == selector:
            return engine
    return None


def provider_for_engine(capability_key: str, selector: str) -> Provider | None:
    engine = engine_for(capability_key, selector)
    return PROVIDERS.get(engine.provider) if engine else None


# In service-account mode the library authenticates with a JSON credentials
# file and never reads GOOGLE_GEMINI_API_KEY, so the API key is not required.
GOOGLE_SERVICE_ACCOUNT_KEYS: tuple[EnvKey, ...] = (
    EnvKey("GOOGLE_APPLICATION_CREDENTIALS", secret=False, must_be_file=True),
)


def google_uses_service_account() -> bool:
    """True when Google auth is configured for service-account credentials
    (GOOGLE_APPLICATION_CREDENTIALS) rather than an API key."""
    return os.environ.get("GOOGLE_AUTH_METHOD", "api_key").strip().lower() == "service_account"


# Backwards-compatible private alias.
_google_uses_service_account = google_uses_service_account

# With a named AWS profile (an `aws login` or SSO profile, say), boto3 resolves
# credentials from ~/.aws and the static key variables are not needed. boto3
# reads static keys before the profile, so they must be unset in that mode.
AWS_PROFILE_KEYS: tuple[EnvKey, ...] = (
    EnvKey("AWS_PROFILE", secret=False),
    EnvKey("AWS_REGION", secret=False, optional=True, default="us-east-1"),
)


def aws_uses_profile() -> bool:
    """True when AWS_PROFILE names a profile for boto3's credential chain."""
    return bool(os.environ.get("AWS_PROFILE", "").strip())


def required_env_keys(provider: Provider) -> tuple[EnvKey, ...]:
    """The env keys a provider needs, honoring Google's service-account mode
    (GOOGLE_APPLICATION_CREDENTIALS replaces the API key) and AWS profile mode
    (AWS_PROFILE replaces the static access keys)."""
    if provider.key == "google" and _google_uses_service_account():
        return GOOGLE_SERVICE_ACCOUNT_KEYS
    if provider.key == "aws" and aws_uses_profile():
        return AWS_PROFILE_KEYS
    return provider.env_keys


def missing_keys(provider: Provider) -> list[EnvKey]:
    missing: list[EnvKey] = []
    for key in required_env_keys(provider):
        if key.optional:
            continue
        value = os.environ.get(key.name, "").strip()
        if not value or (key.must_be_file and not Path(value).is_file()):
            missing.append(key)
    return missing


def provider_configured(provider: Provider) -> bool:
    return not missing_keys(provider)
