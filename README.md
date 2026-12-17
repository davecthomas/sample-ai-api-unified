# sample-ai-api-unified

A **Textual full-screen TUI** that exercises every capability of
[`ai-api-unified`](https://pypi.org/project/ai-api-unified/) with real provider
calls. Use it to explore the library, compare providers and models, and see
the middleware system at work.

**In one sentence:** a runnable Python sample app showing how one API calls
OpenAI, Anthropic Claude, Google Gemini, and AWS Bedrock for LLM completions,
multi-turn conversations with tool calling, structured output, classification
with probabilities, automatic model fallback, embeddings, image generation,
video generation, text-to-speech, and live spoken conversations with Amazon
Nova Sonic or OpenAI Realtime. Prompts and conversations can turn on the
provider's built-in tools, such as web search, and a Google ADK agent can send
its model calls through the library. It targets ai-api-unified 4.18, and can
also send its completions through the
[ai-api-unified-http](https://github.com/davecthomas/ai-api-unified-http)
gateway (1.45) instead of calling providers directly.

The app follows semantic versioning. [CHANGELOG.md](CHANGELOG.md) lists each
release and what raises each part of the version.

Out of the box, completions run on Anthropic Claude (`claude-opus-5`) with
Google Gemini (`gemini-3.8-flash`) as the fallback. Embeddings, images, video,
and voice run on Google, since Anthropic does not offer those. Classification
runs on Google's Gemini Decisions API, and speech-to-speech runs on Amazon
Nova Sonic, with OpenAI Realtime as the other engine. Change any of it from the
Providers screen.

The TUI has sidebar navigation, a collapsible observability pane, and modal
dialogs, with a screen for each capability: completions, conversation, a Google
ADK agent, structured responses, classification, embeddings, image generation, video generation, voice, speech-to-speech,
middleware, observability, and providers/config. Under the navigation, two
**Acting as** pickers choose a customer and a project; every call after that is
tagged with them, and the Observability screen filters the log and the spend
by either one. On every screen the controls sit at the top, the primary
action button sits directly below the input it acts on, and the response shows
in its own scrollable region so long completions are never clipped. Each screen
is a single scrolling column, so the observability pane below the response is
always reachable even when the controls fill a short terminal. The pane
collapses by default (toggle with `o`) to keep the space for the response, and
expanding it scrolls it into view.

## What it covers

| Capability | Library surface |
| --- | --- |
| Completions | `send_prompt_with_result` and `asend_prompt_with_result` (the reply plus the engine, model, tokens, cost, cache hit, thinking, guardrail flags and fallback that served it), `send_prompt_streaming`, `count_tokens` (Claude and Bedrock). Per-call options: system prompt, `max_response_tokens`, `request_timeout_seconds`, thinking level, prompt-cache hint, response-cache mode, a model pin, attached images, and built-in tools (`other_params.builtin_tools`; see [Built-in tools](#built-in-tools)). A streamed prompt shows its tools after the last piece. `submit_batch`/`get_batch`/`get_batch_results` (Claude Message Batches), pricing and lifecycle via `capabilities.pricing` and `compute_completion_cost` |
| Conversation | Multi-turn `send_conversation` → `AITurnResult` (text, `finish_reason`, `usage`, cost, and built-in tool results), with the same options panel plus temperature, no fallback, and `builtin_tools=`; Continue resumes a turn that finished `paused`, and Approve or Deny answers an MCP server's approval request; a streamed turn via `send_conversation_streaming` (text as the model writes it, then the finished `AITurnResult`); a caller-owned tool-use loop with `AITool` + `extend_messages_with_turn` + `build_tool_result_message` (gated on `supports_tool_use`); an async turn via `asend_conversation` on the event loop (gated on `supports_async`); a fail-fast turn with `request_timeout_seconds` + `provider_options` carrying the reserved `retry_policy` override |
| Google ADK agent | `ai_api_unified.adk.UnifiedLlm` as the model of an ADK `LlmAgent` with a `get_weather` tool; a new `UnifiedLlm` and `Runner` for every turn on a `SqliteSessionService` session, resumed after a restart; streaming with `RunConfig(streaming_mode=StreamingMode.SSE)` and Stop; each response's `custom_metadata["ai_api_unified"]` (engine, model, provider, pin or router tier, cost); a model pin (`ai-api-unified/<engine>:<model>`) and `provider_options={"retry_policy": "none"}`. See [Google ADK agent](#google-adk-agent) |
| Structured responses | An editable prompt and JSON schema, with Person, Sentiment, Contact card and Invoice lines templates. `send_structured_output` and `asend_structured_output` with `response_schema` return `AIStructuredOutputResult` (parsed `data`, `finish_reason`, usage, cost, and the model that answered). Options: system prompt, max tokens, timeout, temperature, thinking, prompt and response cache, model pin, no fallback, and images as `media_part`s. `StructuredOutputValidationError` shows the raw answer. `strict_schema_prompt` runs on the same schema, and its 2,048-token floor raises `StructuredResponseTokenLimitError` |
| Classification | `AIFactory.get_ai_classifier_client()`; `classify_choice`, `classify_predicate`, and `classify_score` → `AIClassificationResult` (`choice`, `probability`, `score`, `probabilities`, `confidence`, `usage`, `latency_ms`); the engine's `capabilities` (question kinds, `pricing`); pictures described first through `send_conversation` with `media_part`, since no classifier reads images |
| Embeddings | `generate_embeddings`, batches, cosine similarity, multimodal embeddings (`gemini-embedding-2`), capabilities descriptor |
| Image generation | `generate_images` with per-provider properties (aspect ratio, size) |
| Video generation | Blocking `generate_video`, explicit submit/poll/download job control, frame extraction |
| Voice | TTS through your speakers with per-provider voice pickers, speech-to-text roundtrip |
| Speech-to-speech | `AIFactory.get_ai_speech_to_speech_client()` for Nova Sonic or OpenAI Realtime, `open_session(AISpeechSessionConfig)` with a system prompt, voice, turn-detection sensitivity, and an `AITool`; `send_audio` from the microphone, `events()` for reply audio, both sides' transcripts, interruptions, tool calls, and usage; `send_tool_result`; the session's `usage`, cost, `duration_seconds`, and `end_reason` |
| Middleware | Form-based profile editor that generates the YAML config, live observability event pane, per-call cost events (`emit_cost` → `ai_api_call_cost` on the cost topic), PII redaction demos with fabricated PII, the caller-tag lists checked with `validate_observability_tags` |
| Observability | Caller tags (library 4.11): every call runs inside `observability_tags({"customer_id": ..., "project_name": ...})`, so each event carries `tag_customer_id` and `tag_project_name`; the screen filters the events by either tag and totals spend from the `ai_api_call_cost` events |
| Providers & models | Engine/model switching at runtime, in-app API-key onboarding saved to `.env`, completions `retry_policy` selector (`COMPLETIONS_RETRY_POLICY`), model fallback chain to Gemini (`COMPLETIONS_FALLBACKS`, `COMPLETIONS_FALLBACK_ON`), completions through the ai-api-unified-http gateway (`openai-compatible`), and the built-in tool allow and deny lists in `models.json` |
| Model fallback | `AiFallbackCompletions` built by the factory from `COMPLETIONS_FALLBACKS`; a live failover demo on the conversation screen; `turn.provider_engine` / `turn.model_name` and `last_route` show which model answered |

Every provider call renders a live pane showing elapsed time and, when the
observability middleware is enabled, the metadata events the library emits.

In the TUI, the completions, structured, image, video, and voice screens each
have a **Generate** button that uses the completions API to write a fresh
sample prompt (or, for structured, a fresh source text). Every screen also
shows the exact prompt sent to the provider alongside its result — the
structured screen displays the full `strict_schema_prompt` text.

The completions screen has both **Send** (the full reply arrives at once) and
**Stream** (`send_prompt_streaming`), which renders the response token by token
as the provider produces it, with a live cursor and a final chunk count. Ask for
something longer (a story, an explanation) to watch it arrive. **Stop** closes
the stream at its next piece. A stopped stream still bills: the provider
reports no usage for it, so the library prices the tokens it estimates were
used and marks the cost event `estimated`. Streaming is
unavailable while PII redaction middleware is enabled — the library cannot
guarantee redaction across chunk boundaries — and the screen says so if you try.
**Async send** runs the same prompt through `asend_prompt`, awaited on Textual's
event loop rather than a worker thread (gated on `supports_async`).
**Per-call timeout…** sends the prompt with a `request_timeout_seconds` deadline
you pick; the shortest option is deliberately below a normal round trip so you
can watch the call give up.

The **Batch** button exercises Anthropic Message Batches (capability-gated on
`supports_batch`, Claude only today): it submits the sample prompts as one batch,
polls live on a worker thread, and renders each result correlated by `custom_id`
with per-request status and token counts. Batches are asynchronous, so it reports
the batch id and keeps polling; on a non-Claude engine it says the engine has no
batch support.

The conversation screen exercises the engine-agnostic conversation API added in
library 2.14/2.15. **Send turn** calls `send_conversation` and keeps the running
history, showing each turn's `finish_reason` and token `usage`. **Stream turn**
sends the same turn through `send_conversation_streaming`: the answer appears as
the model writes it (and, on Claude with a thinking level set, its reasoning
above it), then the last event's `turn` joins the history like a sent turn,
tool calls included. Every completions engine streams turns from library 4.16.
A stream can fail after some text, for instance when it ends early; the screen
keeps that text above the error and leaves the history as it was. **Stop**
ends a streamed turn the same way as on the completions screen; the history
leaves the stopped turn out, and the message stays in the box. On Bedrock a
streamed turn needs the `bedrock:InvokeModelWithResponseStream` permission. A
streamed turn cannot pin a model, so the library refuses one set in the options
panel. **Tool-use demo**
runs a caller-owned loop: it registers a `lookup_ticket` tool, and when the model
returns `finish_reason == "tool_use"` the app executes the tool locally, feeds the
result back with `build_tool_result_message`, and continues — the whole loop is
shown step by step (gated on `supports_tool_use`). **Async turn** runs the same
call through `asend_conversation` on Textual's event loop (gated on
`supports_async`). **Fail-fast turn** adds the per-call knobs — a
`request_timeout_seconds` deadline plus `provider_options={"retry_policy":
"none"}` — so that one call gets a single attempt while the app-wide
`COMPLETIONS_RETRY_POLICY` stays as it is. Tool use and async name the reason
when the active engine lacks them.

The structured screen shows two paths to the same goal. The primary buttons use
the prompt-engineered `strict_schema_prompt`, while **Structured output (native)**
uses `send_structured_output`, the library's native path (2.15) that maps to each
provider's JSON-schema response format. It renders the parsed `data`, the
normalized `finish_reason` (`complete`/`length`/`refusal`), and token `usage`,
and is gated on `supports_structured_output`. **Structured output (async)** runs
the same extraction through `asend_structured_output` with a per-call timeout
(gated on `supports_async`). Both calls carry observability tags (`screen`,
`demo`), so with the observability middleware on you can see them in the pane
below.

On the providers screen, **Retry policy…** sets `COMPLETIONS_RETRY_POLICY` in
`.env` to `default` (each engine's built-in retries) or `none` (a single
attempt). Provider HTTP failures raise `AiProviderRequestError`; its
`status_code` is shown in the error line so 429/5xx are distinguishable across
engines. When a call asks for something the engine has no implementation for —
a per-call timeout on Bedrock, an async variant with no async SDK — the library
raises `AiProviderCapabilityUnsupportedError`; every screen shows that as a
yellow capability note naming the gate rather than as a red failure.

On the same screen, **Fallback chain…** sets up model fallback (library 2.32).
It writes `COMPLETIONS_FALLBACKS=google-gemini:gemini-3.8-flash` to `.env`,
and asks for Google credentials first if they are missing. You can fail over
on outages, rate limits, exhausted quota, and rejected API keys (the library
default), add `model_unavailable` to also fail over on an unknown or retired
model id, or turn the chain off. The app writes `COMPLETIONS_FALLBACK_ON` only
for the `model_unavailable` option; otherwise it leaves it unset so the
library's default applies, including reasons added in later releases. While
the chain is on, every completions client the app builds is an `AiFallbackCompletions`. When Gemini
answers a request the primary could not, the completions and conversation
screens say which model served it.

The conversation screen's **Failover demo** shows a failover without waiting
for an outage. It builds a client whose primary is the current engine with a
model id that does not exist, and Gemini as the fallback. It also turns on
`model_unavailable` for that one client, so the primary's real 404 moves the
request to Gemini. Since library 3.1 the factory checks every configured model
when it builds a client and refuses a primary the provider reports missing, so
the demo passes a per-call models document (`config={"model_check": {"mode":
"off"}}`) that turns the check off for its client only. The result names the chain and the model that served the
turn. With the observability middleware on, the pane shows the failed call.
The library also logs the move as `ai_fallback_event=failover`.

The embeddings screen's **Related & rank** button ties the two capabilities
together: enter a phrase (e.g. "dogs like to sniff things"), and the completions
model writes five topically related sentences, each is embedded, and the screen
lists them ranked by cosine similarity to your phrase — a hands-on view of what
embedding distance measures.

## Requirements

- Python 3.11–3.13 and [Poetry](https://python-poetry.org/)
- macOS `afplay` (or `ffplay`/`aplay` on Linux) for TTS playback
- For Speech-to-speech: a microphone and speakers (headphones work best), and
  either an OpenAI API key for OpenAI Realtime, or Python 3.12 or later and AWS
  credentials with access to Amazon Nova Sonic in `us-east-1`, `us-west-2`,
  `eu-north-1`, or `ap-northeast-1`. Audio goes
  through `sounddevice`, whose wheels bundle PortAudio on macOS and Windows; on
  Linux install `libportaudio2`.
- API keys for the providers you want to try — the app walks you through
  getting and saving each key the first time you use a provider
- Optional: a running [ai-api-unified-http](https://github.com/davecthomas/ai-api-unified-http)
  gateway, to send completions through it (see
  [The ai-api-unified-http gateway](#the-ai-api-unified-http-gateway))

## Setup

```bash
make setup-local   # app deps + editable install of the local ../ai_api_unified checkout
# or
make setup-pypi    # app deps + latest ai-api-unified release from PyPI
```

Both targets install every provider extra (OpenAI, Anthropic, Google Gemini,
Bedrock, Bedrock speech, OpenAI speech, Azure TTS, ElevenLabs, TypeSafe, video
frames, similarity, PII redaction, Google ADK) and the `en_core_web_sm` spaCy
model used by PII detection.

`make env` seeds `.env` from the local library checkout when one exists,
falling back to `env_template`. A `.env` with zero keys works: when you first
touch a provider, the app shows where to get a key, prompts for it, saves it
to `.env`, and reloads.

### Google authentication

Google has two auth modes, selected by `GOOGLE_AUTH_METHOD`. Set up whichever
mode you use:

- **`api_key`** (default) — set `GOOGLE_GEMINI_API_KEY`.
- **`service_account`** — set `GOOGLE_APPLICATION_CREDENTIALS` to a
  service-account JSON key file (plus `GOOGLE_PROJECT_ID` and `GOOGLE_LOCATION`);
  `GOOGLE_GEMINI_API_KEY` is then unused for auth.

Which mode each Google capability requires (and the same table for every other
provider's key requirements) is a library-level constraint, documented in the
[`ai-api-unified` README's Google authentication section](https://github.com/davecthomas/ai-api-unified#readme).
The short version: voice needs `service_account`, and so does Veo video,
while multimodal-image embeddings need `api_key`. Gemini Omni video runs
under either mode.

To reconcile that split, this app lets you keep `service_account` as your base
(for voice) and also set a `GOOGLE_GEMINI_API_KEY`: the Multimodal screen then
runs its call under a temporary `api_key` override, restoring
`GOOGLE_AUTH_METHOD` afterward. Nothing is persisted, so your saved defaults
never change.

The app recognizes both modes: in `service_account` mode Google reads as
configured once the credentials file exists, without prompting for an API key.
Keep the JSON key file out of version control (`*.json` is gitignored).

## Run

```bash
make run          # Textual TUI, local checkout (default)
make run-pypi     # upgrades to the latest PyPI release first, then runs the TUI
make serve        # the same TUI in a browser tab at http://localhost:8000
make which        # print which library source and version is active
```

`make serve` runs the app on this machine through
[textual-serve](https://github.com/Textualize/textual-serve), one process per
browser tab, so the Speech-to-speech screen still uses this machine's
microphone and speakers. It listens on localhost only; the app holds your API
keys, so do not expose the port. Set `SERVE_PORT` to change the port.

The local checkout path defaults to `../ai_api_unified`; override with
`make run LOCAL_LIB=/path/to/checkout`.

### TUI key bindings

| Key | Action |
| --- | --- |
| `c` | Completions screen |
| `e` | Embeddings screen |
| `p` | Providers & models screen |
| `o` | Expand/collapse the observability pane |
| `y` | Copy the current result (or error) to the clipboard |
| `q` | Quit |
| `Ctrl+P` | Command palette |

Click a sidebar entry or use the keys above to switch screens. Buttons and list
items respond to both mouse and keyboard. Long provider calls run on a
background thread so the UI stays responsive, and the collapsible pane streams
observability events when that middleware is enabled — press `o` (or click its
header) to open it.

## Switching providers, models, and voices

Use **Providers & models** (or the switch options inside each capability menu)
to change engines and models at runtime. The library resolves engines from the
environment on every factory call, so changes apply immediately and persist to
`.env`. Voice menus list each provider's real voice catalog and play synthesis
through your speakers; no audio file is kept.

The menus cover every provider implementation and every model each one lists;
the registry's remaining synonyms (`bedrock`/`nova` aliases, `rerank`,
`canvas`) route to the same providers and are reachable through the custom
engine option:

| Capability | Engines |
| --- | --- |
| Completions | `openai` and `openai-responses` (GPT-6.3/6.2/6.1/6/5.6/5.5/5.4/5.2 and the deprecated 4.1/4o, via Chat Completions or the Responses API; `gpt-5.6-luna` by default), `claude` (native Anthropic Messages API: Fable 5.2/5.1/5, Opus 5.5/5/4.8/4.7/4.6, Sonnet 5.5/5/4.6, Haiku 5.5/4.5 — counts tokens), `google-gemini` (Gemini 4 Neon/Carbon/Hydrogen, 3.8/3.7/3.6/3.5 Flash, 3.5/3.1 Flash-Lite, 3.1 Pro preview, 2.5 Pro/Flash/Flash-Lite), `openai-compatible` (the [gateway](#the-ai-api-unified-http-gateway)), `bedrock` (any Bedrock model: Amazon Ergo, Nova and Nova 2 Lite, DeepSeek, Qwen, GLM; AWS offers GLM 5.3 and 5.4 to eligible accounts only), and the Bedrock-routed `nova`, `anthropic` (Claude 5.x on Bedrock), `llama`, `mistral`, `cohere`, `ai21` |
| Embeddings | `openai` (3 models), `google-gemini` (`gemini-embedding-001`, multimodal `gemini-embedding-2`), `titan` (v1, v2) |
| Images | `openai` (`gpt-image-2.6`/`2.5` Sunburst and Flare, `gpt-image-2`), `google-gemini` (`gemini-nano-banana-3`, `gemini-nano-banana-2.1`, `gemini-3.1-flash-image`, `gemini-3.1-flash-lite-image`, `gemini-3-pro-image`, `gemini-2.5-flash-image`), `nova-canvas` |
| Videos | `openai` (no models: OpenAI retired Sora on 2026-09-24), `google-gemini` (`gemini-omni-1.2-flash` by default, under either Google auth method; the Vertex-only `veo-3.1-generate-001`, `veo-3.1-fast-generate-001`, and `veo-3.1-lite-generate-001`), `nova-reel` |
| Classification | `google-gemini-decisions` (`gemini-decision-1`), `openai-decisions` (`gpt-6-luna`, public beta), `jev` (TypeSafe; pick-one questions only), and through structured output `claude`, `google-gemini`, `openai`, `openai-responses`, `openai-compatible`, and `bedrock` (Ergo, DeepSeek, Qwen, GLM) |
| Voice | `openai`, `google` (`gemini-3.8-flash-tts` by default, `gemini-3.8-flash-lite-tts`, and three Gemini TTS models Google retires in 2027), `azure`, `elevenlabs` |
| Speech-to-speech | `nova-sonic` (`amazon.nova-2-5-sonic` by default, `amazon.nova-2-sonic-v1:0`), `openai-realtime` (`gpt-realtime-2.1` by default, `gpt-realtime-2.1-mini`, `gpt-realtime-1.5`) |

Every model menu also takes a custom model name, so new releases are usable
before this catalog updates. A registry-sync test
(`tests/test_catalog_registry_sync.py`) fails if the catalog drifts from the
installed library, or if a menu offers a model the library's pricing registry
marks retired.

When a saved model has been retired (an `.env` written by an older build, say
`gpt-image-1` or an Imagen model), the screen switches it to the engine's
default before the call and says so. Deprecated models still run until their
shutdown date and are left alone.

## Built-in tools

A built-in tool is one the provider defines and usually runs, such as web
search, a code sandbox, or image generation. Open Options on the Completions
or Conversation screen. The picker lists each tool the current model offers
(`capabilities.builtin_tool_specs`), with its description. Switch one on to
see its settings, built from its spec. A required setting, such as an MCP
server's label and URL, must be filled before the call goes out.

Under the answer the app shows:

- how often each tool ran, and the tool fee included in the cost (on Gemini
  2.5 and older, a web search counts only when a page grounded the answer,
  though Tool calls still lists it);
- the tools with no price on record, which the cost leaves out;
- each tool call's input and output;
- the sources the answer cites.

Files that come back as bytes, such as generated images and plots, are saved
under `./generated_files`. A file the provider keeps shows its id.

Some tools ask the caller to do the work on its own machine: shell, text
editor, apply patch, and memory. This app runs none of them, so the picker
leaves them out. When an MCP server's settings require approval, the
Conversation screen shows the request with Approve and Deny buttons.

`completions.builtin_tools` in `models.json` decides which tools calls may
offer. A pattern names a kind (`web_search`), an engine and kind
(`claude:code_*`), or the provider's own name for the version a call sends
(`claude:web_search_20250305`). Set the allow and deny lists on the Providers
screen. After a save,
the screen shows the tools the model offers now. If the library refuses the
lists, the file goes back as it was. `models_example.json` has an example:
Claude keeps every tool, the other engines get a shorter list, and no engine
gets the tools that run on the caller's machine. The library reads
`./models.json`, or the file `AI_MODELS_CONFIG` names.

## Google ADK agent

[Google ADK](https://google.github.io/adk-docs/) agents call their model
through a model class. ai-api-unified 4.18 ships one, `UnifiedLlm`
(`ai_api_unified.adk`, from the `adk` extra). An agent built on it sends each
model call through a completions client built like
`AIFactory.get_ai_completions_client()`, so it uses the completions engine,
model, and fallback chain set on the Providers screen.

The Google ADK agent screen runs an `LlmAgent` with one tool, `get_weather`,
which returns a fixed temperature for each city. `UnifiedLlm` keeps nothing
between calls: the ADK session holds the conversation and each turn's
provider data. So the screen sends every turn through a new `UnifiedLlm` and
`Runner`, which read the session from SQLite (`adk_sessions.db`, in the folder
the app runs from). The screen opens on the newest stored session, so you can
quit the app and carry on where you left off. **New session** starts over;
earlier sessions stay in the file.

- **Send** runs a turn. The transcript shows each message, the model's
  reasoning when it returns any, each tool call and its result, and under each
  model response the line the library adds to its
  `custom_metadata["ai_api_unified"]`: engine, model, provider, model pin or
  router tier, tokens, and cost. A line under the transcript counts the
  turn's model calls and tool calls and adds up their cost.
- **Stream** runs the turn with `RunConfig(streaming_mode=StreamingMode.SSE)`:
  partial events carry the text as the model writes it, and a final event
  holds the whole response. **Stop** ends the turn at its next piece. The
  session keeps the message but not the partial answer, and the library
  prices the stopped call from the tokens it estimates were used.
- **Demo** starts a new session and asks for the weather in Lisbon, a turn
  that calls the tool. Then a second `UnifiedLlm` streams the answer to a
  follow-up: which city, and what temperature did the tool report? The
  second model can answer only from the tool result stored in the session.
- **pin the selected model** names the agent's model
  `ai-api-unified/<engine>:<model>`, from the engine bar, which pins every
  call to that model. A pinned model answers in one piece, even when
  streamed.
- **one attempt** passes `provider_options={"retry_policy": "none"}`, which
  turns off the provider SDK's retries for the agent's calls.

The agent's model calls are conversation turns, so, as on the Conversation
screen, the agent cannot run while PII redaction is on. Its calls carry the
customer and project picked under **Acting as**, like every other call.

## Classification

A classifier answers one narrow question about an input: which option fits
(pick one), whether a condition holds (yes / no), or where it sits on an
ordered scale. The Classification screen asks such questions of bundled cases
and shows each answer with its probability, latency, and cost:

| Case | Kind | Inputs |
| --- | --- | --- |
| Which decade said it? | pick one | slang lines from five eras, and one that mixes them |
| Where did the money go? | pick one | bank statement rows |
| Is it sarcastic? | yes / no | product reviews |
| Page someone at 3 a.m.? | yes / no | log lines |
| Would a cat knock it off the table? | yes / no | objects on a table |
| How spicy does it sound? | scale | menu descriptions |
| How healthy is pump P-7? | scale | sensor readings as JSON |
| Read the chart | pick one | bar charts (pictures) |
| What does the signal say? | pick one | traffic signals, one of them out (pictures) |
| How much fuel is left? | scale | fuel gauges (pictures) |
| Postcard-worthy? | yes / no | the app's three original sample pictures |

- **Classify** asks the engine shown at the top. With none set, the first
  Classify picks the first engine you have keys for, starting with
  `google-gemini-decisions`. **Engine…** and **Model…** change it.
- **Compare engines** asks the same question of every classifier you have
  keys for: Gemini Decisions, OpenAI Decisions, Jev, Claude, Gemini, and
  OpenAI. It shows the engines' answers side by side and how many items they
  agree on. An engine that cannot answer the question kind, or failed every
  item (an account out of credits, say), gets one line at the end.
- Type in the text box to ask the case's question about your own text.
- **Probabilities.** The Decisions engines and Jev report a probability for
  each answer. Engines that classify through a chat model's structured
  output (Claude, Gemini, OpenAI) give a hard answer, marked as such.
- **Pictures.** No classifier in library 4.11 reads images, so the completions
  engine describes each picture first (it must accept images: Claude, Gemini,
  and OpenAI do) and the classifier answers from that description, which the
  result shows. Each description is asked for observations only, such as bar
  heights or which lamp is lit, so the classifier makes the call. Descriptions
  are kept for the session, so re-running a case or comparing engines
  describes each picture once.
- **Cost.** The Decisions engines bill input tokens only, at $0.10 per million:
  a whole case costs about a hundredth of a cent. Describing pictures costs
  more, about a third of a cent per picture on Claude Opus.

`google-gemini-decisions` needs `GOOGLE_GEMINI_API_KEY` even with
`GOOGLE_AUTH_METHOD=service_account`, because Vertex AI does not serve the
Decisions API. `jev` needs `TYPESAFE_API_KEY`.

## Speech-to-speech

The Speech-to-speech screen holds a live spoken conversation with Amazon Nova
Sonic or OpenAI Realtime through `AIFactory.get_ai_speech_to_speech_client()`.
Press **Start** and speak; pause and the model answers. **Stop** ends the
session and shows its length, token counts, and cost.

| | Nova Sonic | OpenAI Realtime |
| --- | --- | --- |
| Credentials | AWS (an `AWS_PROFILE` works), Python 3.12 or later | `OPENAI_API_KEY` |
| Longest session | 8 minutes | 60 minutes |
| Ends without speech | after about 5 minutes; the status line warns a minute before | never |
| Speech tokens per million, in / out | $3 / $12 | $32 / $64 (`gpt-realtime-2.1`), $10 / $20 (`-mini`) |
| Voices | 16; some speak every language | 10; every one speaks every language |

Silence, muted or from the echo guard, does not count as speech.

- **Echo guard** (on by default) turns the mic off while the model talks, and
  for half a second after. Through speakers the mic hears the model, which
  takes its own voice for you talking over it, stops, and answers itself. With
  the guard on you cannot interrupt by voice. With headphones, turn it off and
  talk over the model to interrupt it; the app drops the reply audio it has not
  played yet.
- **Mute mic** and the echo guard send silence in place of your voice. The
  model's clock runs on incoming audio, so the app keeps streaming while the
  mic is off.
- The model's words show dim while it is still speaking them, then settle on
  the words it spoke. A reply you interrupt shows struck through.
- **get_current_time tool** offers the model a tool that returns your local
  date and time, so "what time is it?" makes a tool call you can watch in the
  transcript.
- **Engine…**, **Model…**, **Voice…**, the system prompt, and **turn
  detection** (`high` answers after short pauses, `low` waits longer) apply to
  the next session. Engine… marks an engine that cannot start here and says
  why. Voice… lists each voice's locale, gender, and the other languages it
  speaks, and needs no credentials: the list is the library's own. Start
  needs them.

The library has no default speech-to-speech engine. The first Start, or the
first Voice…, picks the first engine that can start here, Nova Sonic before
OpenAI Realtime, and saves it as `SPEECH_TO_SPEECH_ENGINE` in `.env`.

## The ai-api-unified-http gateway

[ai-api-unified-http](https://github.com/davecthomas/ai-api-unified-http) runs
this library as an HTTP service that holds the provider keys. It serves OpenAI's
chat API at `/openai/v1`, so the library's `openai-compatible` engine reaches it
with a base URL and the gateway's own key. The completions, conversation, and
structured screens then run through the gateway. Embeddings, images, video, and
voice still call providers directly.

1. Start a gateway. From an ai-api-unified-http checkout, `make serve` listens on
   `http://localhost:8080` with the key `local-dev-key`.
2. On **Providers & models**, switch Completions to `openai-compatible`. The key
   dialog fills in `OPENAI_COMPATIBLE_BASE_URL` with the local address; enter
   the key. Both are saved to `.env`.
3. Pick a model: `claude`, `google-gemini`, `openai`, `openai-responses`, or
   `bedrock`. Each is a bare engine id that the gateway answers with that
   engine's default model.

With gateway 1.45.1 and library 4.11.0, a prompt, a structured answer, and the
conversation screen's tool loop all run through this route. Its limits:

- **Model ids are bare engine names.** The library checks the configured model
  against the server's `/models` list when it builds a client. The gateway lists
  only bare engine ids and the models its own `models.json` selects, so `auto`
  (difficulty routing) and `<engine>:<model>` ids are refused with "not
  available and cannot be pruned", even though the gateway would serve them.
- **No cost in the app.** The gateway prices each call (`X-AI-Cost-USD` and
  `ai_api_unified.usd_cost` on the response), but the library's
  `openai-compatible` engine does not read them, and it cannot price a bare
  engine id.
- **Caller tags stay in the app's own log.** The app's events for a gateway
  call carry the customer and project, but the gateway's events do not: the
  library's `openai-compatible` engine sends no OpenAI `metadata`, which is
  what gateway 1.45 reads as a call's tags.
- Plain `http://` is accepted only for `localhost`; a remote gateway needs
  `https://`.

## Middleware

The **Middleware** menu edits a profile through menus, writes the YAML the
library expects to `config/middleware.yaml`, and points
`AI_MIDDLEWARE_CONFIG_PATH` at it.

- **Observability**: metadata-only input/output/error events per call, shown
  live in the console pane and after each call.
- **Caller tags**: the customer IDs and project names the sidebar's Acting as
  pickers offer, comma-separated. Enter or **Save caller tags** saves them to
  `.env` (`SAMPLE_CUSTOMER_IDS`, `SAMPLE_PROJECTS`) after checking each value
  with the library's `validate_observability_tags`. They start as two mock
  customers, `cus_acme` and `cus_globex`, and two projects, `support-bot` and
  `doc-search`.
- **PII redaction**: before/after tables over fabricated PII samples, plus a
  live echo test proving the provider only ever receives redacted text.

## Observability by customer and project

Library 4.11 adds caller tags: `observability_tags({...})` puts your own
fields on every event a call logs, cost events included. The app uses two,
`customer_id` and `project_name`, so you can filter on each one separately.
The second is not `project` because the ai-api-unified-http gateway sets
`project` itself and refuses it from a client.

1. Pick a customer and a project under **Acting as** in the sidebar. The picks
   persist in `.env` (`SAMPLE_CUSTOMER_ID`, `SAMPLE_PROJECT`); pick "no
   customer" or "no project" to send calls without that tag.
2. Send anything on any screen, with any provider: a prompt, a conversation
   turn, a classification, an embedding, a picture, a voice clip. The call
   runs inside `observability_tags`, so its input, output, error, and cost
   events carry `tag_customer_id` and `tag_project_name`. The app reads the tags
   when you start the action, so changing a pick mid-call does not relabel it.
3. Open **Observability**. Filter by customer, by project, or both, over this
   session, today, the last 7 days, or every saved day, and show all events,
   calls, cost, or errors. Two tables total the calls, errors, tokens, and
   dollars by customer and by project for whatever the filters leave, so
   picking a project shows which customers spent on it, and picking a customer
   shows how their spend splits across projects.

Spend comes from the per-call `ai_api_call_cost` events, so it needs the
observability middleware and **emit cost** on (Middleware screen); the screen
says so when either is off. Each call's `ai_api_request_cost` event repeats
those dollars, so the totals leave it out. A stream stopped early has a cost
from estimated tokens: its event says "estimated", and the totals count how
many such calls they include.

The app also saves the same events one per line to
`logs/events-<date>.jsonl`, so anything that reads JSON can filter them. The screen prints the `jq` command
for its current filters, for example:

```bash
jq -c 'select(.tag_customer_id == "cus_acme" and .tag_project_name == "support-bot")' logs/events-2026-12-10.jsonl
```

## Troubleshooting

- **Google voice fails with 403/401 under an API key**: the Gemini TTS/STT
  endpoints reject API keys ("API keys are not supported by this API" or
  "Expected OAuth2 access token"). Use `GOOGLE_AUTH_METHOD=service_account`
  with a service-account JSON key (see [Google authentication](#google-authentication))
  on a project where the Cloud Text-to-Speech, Cloud Speech-to-Text, and
  Vertex AI APIs are enabled and billing is attached.
- **Google 403 "API has not been used in project N before or it is disabled"**:
  enable the named API on that project at
  `https://console.developers.google.com/apis/api/<service>/overview?project=<N>`
  (the exact URL is printed in the error), then retry after a minute.
- **Bedrock engines fail with credential errors**: AWS session tokens
  (`AWS_SESSION_TOKEN`) expire; refresh them and update `.env` via the
  Providers & models menu. Or set `AWS_PROFILE` to a profile in `~/.aws` (an
  `aws login` or SSO profile) and leave the static key variables unset: boto3
  reads static keys before the profile. With `AWS_PROFILE` set, the app treats
  AWS as configured without static keys.
- **Bedrock refuses Stream or Stream turn with AccessDenied**: streaming calls
  `InvokeModelWithResponseStream`, a separate IAM action from `InvokeModel`. Add
  `bedrock:InvokeModelWithResponseStream` to the role or user's policy.
- **OpenAI voice on an old library**: ai-api-unified 2.6.0's `AIVoiceOpenAI`
  references an undefined `user` field; the app shims it at client creation.
  Current releases define it, and the shim does nothing.
- **`... is set in the environment or .env; settings other than secrets live in
  models.json` in the log**: library 3.5 deprecated the `.env` selection keys
  (`COMPLETIONS_ENGINE` and the rest) in favor of `models.json`. They still work
  and still override the file, so the warning is harmless. The app keeps them in
  `.env` so a menu change applies at once; the warning goes to `./logs` only.
- **Imagen or Veo failures on a fresh key**: image and video generation need
  a billing-enabled Google project; free-tier AI Studio keys may be rejected.
- **The OpenAI dashboard no longer lists the app's calls**: from library 4.17
  every OpenAI call sends `store: false`, so OpenAI keeps no copy. A call that
  passes `provider_options={"store": True}` is kept.
- **`Gemini has no model 'veo-...'` (404)**: Google took Veo off the Gemini
  Developer API on 2026-10-22, and Vertex AI serves it from regional endpoints
  only. A Veo model needs `GOOGLE_AUTH_METHOD=service_account` and a
  `GOOGLE_LOCATION` such as `us-central1`, not `global`; the video screen says
  which one is missing before the call. `gemini-omni-1.2-flash` runs under
  either auth method. A saved Veo preview model (`veo-3.1-*-preview`), now
  retired, is replaced with the engine default.

- **Classification says `429 quota_exhausted`, or speech-to-speech says
  `credit_balance_exhausted`**: the provider account has run out of credits.
  Compare engines shows it once per engine; add credits with the provider, or
  pick another engine with **Engine…**.
- **Speech-to-speech hears nothing**: on macOS the app that runs it (your
  terminal, or the one running `make serve`) needs microphone access in System
  Settings > Privacy & Security > Microphone. Without it the mic records
  silence and no error appears.
- **Speech-to-speech says the model `is served in (...) not <region>`**: Nova
  Sonic runs in four regions. Set `AWS_REGION` to `us-east-1`, `us-west-2`,
  `eu-north-1`, or `ap-northeast-1`.
- **`PortAudio library not found`**: install `libportaudio2` (Linux). macOS and
  Windows wheels include it.

- **Gemini fallback fails with `404 NOT_FOUND ... Publisher model ...
  gemini-3.8-flash`**: under `service_account` auth, Vertex AI serves Gemini
  3.x models from the `global` location, not from a region. Set
  `GOOGLE_LOCATION=global` in `.env`.

## Logs

The app writes a datestamped observability log to `./logs/observability-<date>.log`
(gitignored) each session. It captures the middleware's observability events plus
the library's own INFO/ERROR output, so a failed call — a video download, a
provider init error — can be inspected after the fact. The path is also recorded
as the first line in the observability pane.

Beside it, `./logs/events-<date>.jsonl` holds the same events as JSON, one per
line, with every field the library logged. The Observability screen reads
these files for periods before the current session.

## Development

```bash
make test      # unit tests (no network)
make lint      # ruff + black --check
make format
make assets    # regenerate the bundled sample images
```

## License

MIT
