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
