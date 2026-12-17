# AGENTS.md

Guide for AI coding agents working in this repository.

## What this repo is

`sample-ai-api-unified` is a runnable Python sample app for the
[`ai-api-unified`](https://pypi.org/project/ai-api-unified/) library. It is a
Textual terminal UI (TUI) that calls real providers (OpenAI, Anthropic Claude,
Google Gemini, AWS Bedrock, Azure, ElevenLabs) through the library's single API.
Each screen covers one capability: completions, conversations with tool calling,
a Google ADK agent, structured output, classification, embeddings, image generation, video generation, voice,
speech-to-speech, middleware, observability, and providers. The providers screen also sets up model fallback.

It is a demo and a manual test bed for the library, not a library itself.

## Layout

- `src/sample_ai_api_unified/tui/screens/` — one screen per capability. Each
  subclasses `CapabilityScreen` (`base.py`) and sets `capability`, which gives
  it the engine bar (`tui/widgets/engine_bar.py`): the engine, the model, and
  pickers for both, including a custom model id. Before a call a screen checks
  `require_text` for its input and `require_ready` for the engine
- `src/sample_ai_api_unified/readiness.py` — whether an engine can run here
  (Python version, credentials) and serve the selected model (Veo needs a
  Google service account and a regional endpoint), and the sentence that
  tells the user why not
- `src/sample_ai_api_unified/catalog.py` — engines and models offered in the
  menus; `tests/test_catalog_registry_sync.py` keeps it in sync with the library
- `src/sample_ai_api_unified/state.py`, `envfile.py` — runtime engine/model
  selection, persisted to `.env` and applied to `os.environ`
- `src/sample_ai_api_unified/fallback.py` — model fallback chain settings
  (`COMPLETIONS_FALLBACKS`, `COMPLETIONS_FALLBACK_ON`)
- `src/sample_ai_api_unified/speech.py` — the speech-to-speech session loop,
  audio devices, and transcript, kept out of the screen so tests drive them
  with fakes (`tests/speech_fakes.py`)
- `src/sample_ai_api_unified/adk_agent.py` — the Google ADK agent: an
  `LlmAgent` on the library's `UnifiedLlm` with a `get_weather` tool, its
  SQLite session store (`paths.ADK_SESSIONS_PATH`), a turn, and the transcript
  with each response's `custom_metadata` line. `run` runs its coroutines on
  one event loop that stays open, in the calling worker's context, so the
  call tags carry over; tests drive it with a scripted ADK model
  (`tests/adk_fakes.py`)
- `src/sample_ai_api_unified/prompt_options.py` — the per-call options a prompt
  carries (system prompt, max tokens, timeout, thinking, prompt and response
  cache, model pin, images, and for conversation and structured calls
  temperature and no fallback), as `other_params` or as those calls' keyword
  arguments. `tui/widgets/prompt_options.py` is the panel that collects them,
  and `tui/widgets/builtin_tools.py` its built-in tools picker
- `src/sample_ai_api_unified/builtin_tools.py` — the model's built-in tool
  specs (from a client built on a worker, kept per engine, model, and
  `models.json` version), the tools the app offers (the ones the provider
  runs), each option's parsing by its spec type, the `AIBuiltinTool` entries
  a call sends, and saving the files the tools return
- `src/sample_ai_api_unified/models_config.py` — the `models.json` the library
  reads, and the `completions.builtin_tools` allow and deny lists the
  Providers screen edits
- `src/sample_ai_api_unified/structured_schemas.py` — the Structured screen's
  templates, and `prompt_class`, which builds the `AIStructuredPrompt` class
  `strict_schema_prompt` needs from any JSON schema
- `src/sample_ai_api_unified/results.py` — the lines under an answer that say
  how the library served it, read from an `AIPromptResult`: engine, model,
  pin, tier, tokens, cost, cache hit, thinking, guardrail flags, fallback,
  and the built-in tools that ran
- `src/sample_ai_api_unified/classification_cases.py`, `classify.py` — the
  Classification screen's bundled cases, and the runner that classifies them,
  describes their pictures, prices each call, and renders the results; tests
  drive it with fakes (`tests/classify_fakes.py`)
- `src/sample_ai_api_unified/call_tags.py` — the caller tags (customer ID and
  project, library 4.11) every call carries; `CapabilityScreen.run_worker` and
  `run_blocking` wrap each worker with `call_tags.bind`. Code that sets its own
  observability context uses `call_tags.set_context`, which keeps the tags, and
  a thread pool wraps its function in `call_tags.propagate`, since pool threads
  start with an empty context
- `src/sample_ai_api_unified/obs.py`, `obs_view.py` — event capture (text lines,
  event records, and the `logs/events-<date>.jsonl` file), and the filtering
  and spend totals the Observability screen renders
- `src/sample_ai_api_unified/web.py` — `make serve`, the TUI in a browser tab
- `src/sample_ai_api_unified/errors.py` — how a failed call reaches the user
  and the log (see Errors below)
- `env_template` — every setting the app reads, with comments

## How the library is wired

The library reads its configuration from the environment on every
`AIFactory` call. The app changes engines, models, retry policy, and the
fallback chain by writing `.env` and `os.environ`. It does not pass
constructor arguments. The built-in tool allow and deny lists are the one
setting it writes to `models.json` instead, since the library reads them only
there; it rereads the file on every client build.

The `openai-compatible` completions engine is the route through the
`ai-api-unified-http` gateway (a sibling checkout): `OPENAI_COMPATIBLE_BASE_URL`
points at the gateway's `/openai/v1` and `OPENAI_COMPATIBLE_API_KEY` is the
gateway's key. Its model ids are bare engine names, because the library's
configured-model check refuses an id missing from the gateway's `/models` list.

The library is not declared in `pyproject.toml`. `make use-local` installs the
sibling `../ai_api_unified` checkout in editable mode, and `make use-pypi`
installs the latest release, at least `MIN_LIB` in the Makefile. CI installs
the same floor; raise both when the app starts using a newer capability.

## Errors

Every failure goes through `errors.py`. `errors.describe(exc)` picks a
headline, severity, and hint from the library's exception type, and
`errors.report(exc, action=...)` also logs it to the `sample_ai_api_unified`
logger, which the log file under `./logs` records. A screen calls
`CapabilityScreen.report_error`. `run_blocking`, `run_awaitable`, and
`run_streaming` already do, for the call and for rendering its result. A call
that showed something before it failed, such as a stream's text, passes that
markup to `report_error` as `above`, so the error appears under it.

Catch the library's specific exception type where the app has a different
answer for it, and let everything else reach the runner's error boundary. A
new library exception type gets a rule in `errors._RULES`.

## Versioning

The app follows semantic versioning from 1.0.0. `pyproject.toml` holds the
version, and `__version__` in `src/sample_ai_api_unified/__init__.py` must
match it. `CHANGELOG.md` says which changes raise the major, minor, or patch
part. A PR that raises the version changes both files, adds a `CHANGELOG.md`
entry, and ends its commit subject with the version, as in
`feat/x: summary (1.1.0)`. `tests/test_version.py` checks that the two
versions match and that the changelog has the entry. After the PR merges, tag
the merge commit `v<version>`.

## Commands

```bash
make setup-local   # deps + editable local library with all extras
make run           # launch the TUI
make serve         # the TUI in a browser tab at http://localhost:8000
make test          # offline unit tests (no network, no API keys)
make lint          # ruff + black --check
```

Tests must stay offline: fake the factory with `monkeypatch`, as
`tests/test_conversation.py` and `tests/test_fallback.py` do. The
`offline_env` fixture blanks `AI_MODELS_CONFIG`, so a developer's own
`models.json` cannot change a test.
