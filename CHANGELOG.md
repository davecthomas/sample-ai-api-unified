# Changelog

The app follows [semantic versioning](https://semver.org/) from 1.0.0. A
release raises one part of the version:

- **Major**: a change that breaks how someone runs or sets up the app:
  - removes a screen or capability
  - renames or removes a setting in `.env` or `models.json`
  - removes a `make` target or changes what one does
  - requires a newer Python
  - moves the app to a new major version of ai-api-unified
- **Minor**: a new screen, capability, or option, or a newer ai-api-unified
  release within the same major version.
- **Patch**: a bug fix, a documentation fix, or a refactor that changes no
  behavior.

A change to tests or CI alone raises no version.

## [1.2.1] - 2026-12-17

- An answer from the response cache whose built-in tools returned a file
  showed "Unexpected AttributeError" in place of the answer when the cache
  saved money, and left out where the file was saved when it saved nothing.
  It now shows the answer and the file's path.

## [1.2.0] - 2026-12-17

Moves the app to ai-api-unified 4.18.0 or later, and installs its `adk`
extra (google-adk).

- A **Google ADK agent** screen runs an ADK `LlmAgent` on the library's
  `UnifiedLlm`, so each model call the agent makes goes through the
  completions engine. The agent has a `get_weather` tool. Every turn runs on
  a new `UnifiedLlm` and `Runner` that read the session from SQLite
  (`adk_sessions.db`), and the screen opens on the newest stored session, so
  a conversation goes on after the app restarts. Under each answer, a line
  from the response's `custom_metadata` names the engine, model, pin or
  router tier, tokens, and cost. **Stream** uses ADK's SSE streaming, and
  **Stop** ends it. **Demo** runs a tool turn, then a streamed follow-up that
  only the stored history can answer. Switches pin the selected model
  (`ai-api-unified/<engine>:<model>`) and turn off the provider SDK's
  retries (`provider_options={"retry_policy": "none"}`).
- A library module that needs an extra the setup lacks shows how to install
  it, like a missing provider package.

## [1.1.0] - 2026-12-14

Moves the app to ai-api-unified 4.17.0 or later.

- **Stop** on the Completions and Conversation screens closes a stream at its
  next piece. The library prices a stopped stream from estimated tokens, and
  the Observability screen marks those costs estimated. A stopped
  conversation turn stays out of the history.
- Google video defaults to `gemini-omni-1.2-flash`, which runs under either
  Google auth method. The Veo models are now `veo-3.1-generate-001`,
  `veo-3.1-fast-generate-001`, and `veo-3.1-lite-generate-001`, served on
  Vertex AI only. The video screen says what to change when the auth method
  or region cannot serve Veo. It no longer switches a service-account setup
  to API-key auth for the call.
- New models: `gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`,
  `gemini-4-neon`, `gemini-nano-banana-3` (images), and GLM 5.3 and 5.4 on
  Bedrock, which AWS offers to eligible accounts only.
- The menus drop the Veo preview models, which Google shut down on
  2026-10-22, and `gemini-4-argon`, which Google ends on 2026-12-15. A saved
  Veo preview model is replaced with the engine default.
- The line under an answer counts tokens written to the prompt cache, and
  calls priced from estimated tokens.

## [1.0.0] - 2026-12-14

The first stable release, on ai-api-unified 4.16.0 or later. It has a screen
for each capability the library offers: completions, conversations with tool
calling and built-in tools, structured responses, classification, embeddings,
image and video generation, voice, speech-to-speech, middleware,
observability, and providers with model fallback. The README lists the
library calls each screen makes.

The menus no longer offer the models ai-api-unified 4.16.1 retired: OpenAI's
`gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-image-1.5`, and `gpt-image-1-mini`,
and Bedrock's `amazon.nova-premier-v1:0` and Claude 3.5 Haiku. The app
replaces a saved choice of one of them with the engine's default model and
says so.

Versions 0.1.0 to 0.18.0 are in the git history. Their commit subjects end
with the version they released.
