"""Completions screen: one prompt, with per-call options, sent four ways.

Send uses ``send_prompt_with_result``, whose result names the engine and model
that answered, the tokens, the cost, and any fallback; Async send awaits its
twin, ``asend_prompt_with_result``. Stream uses ``send_prompt_streaming``.
Count tokens asks the provider without running the prompt.
"""

from __future__ import annotations

import asyncio
from typing import Any

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Input

from ... import builtin_tools, catalog, results, samples, state
from ...prompt_options import PromptOptions
from ..modals import ChoiceModal
from ..widgets import PromptOptionsPanel
from .base import CapabilityScreen

CAPABILITY = "completions"

# Batch completions (the claude engine). The demo batch is small and polled on
# a worker thread with a bounded wait. A real batch finishes server-side, so on
# timeout the app reports the batch id.
BATCH_TIMEOUT_SECONDS = 300.0
BATCH_POLL_SECONDS = 15.0

DESCRIBE_PROMPT = "Describe this image in two sentences, mentioning shapes and colors you see."
#: The Sample prompt menu's entry that attaches a bundled picture.
DESCRIBE_SAMPLE = "\x00describe"


def _batch_status_text(job) -> str:
    """One-line live status while a batch is processing."""
    parts = [f"status {job.status.value}"]
    for field, label in (
        ("processing_count", "processing"),
        ("succeeded_count", "succeeded"),
        ("errored_count", "errored"),
    ):
        value = getattr(job, field, None)
        if value:
            parts.append(f"{value} {label}")
    return f"Batch {job.batch_id}\n" + ", ".join(parts) + "\n\n(polling; batches are asynchronous)"


def _batch_results_text(job, results, prompt_by_id: dict[str, str]) -> str:
    """The ended batch: a per-request block keyed by custom_id (results arrive
    out of order, so sort for a stable view)."""
    header = (
        f"Batch {job.batch_id} — {job.status.value}\n"
        f"{job.succeeded_count or 0} succeeded, {job.errored_count or 0} errored "
        f"of {job.request_count or len(results)}\n"
    )
    blocks = [header]
    for item in sorted(results, key=lambda r: r.custom_id):
        prompt = prompt_by_id.get(item.custom_id, "")
        body = item.text if item.text is not None else (item.error_message or "")
        tokens = ""
        if item.provider_completion_tokens is not None:
            tokens = (
                f"  [{item.provider_prompt_tokens or 0} in / "
                f"{item.provider_completion_tokens} out tokens]"
            )
        blocks.append(
            f"[{item.custom_id}] {item.status.value}{tokens}\n"
            f"  prompt: {prompt}\n"
            f"  reply:  {body.strip()}"
        )
    return "\n\n".join(blocks)


def _model_info(model_name: str):
    """The pricing registry's lifecycle/pricing entry for the current model."""
    from ai_api_unified.pricing import get_model_info

    provider = catalog.provider_for_engine(CAPABILITY, state.current_engine(CAPABILITY))
    key = catalog.pricing_provider(provider.key) if provider is not None else None
    if key is None:
        return None
    return get_model_info(key, model_name)


def _answer(prompt: str, options: PromptOptions, reply: str) -> str:
    """The prompt, what was attached, and the reply, as escaped markup."""
    lines = []
    if options.system_prompt:
        lines.append(f"System prompt:\n{escape(options.system_prompt)}\n")
    if options.images:
        lines.append("Images: " + escape(", ".join(path.name for path in options.images)) + "\n")
    lines.append(f"Prompt:\n{escape(prompt)}\n\nResponse:\n{escape(reply)}")
    return "\n".join(lines)


class CompletionsScreen(CapabilityScreen):
    title_text = "Completions"
    subtitle_text = "Send for a full reply, or Stream to watch it arrive."
    capability = CAPABILITY

    def compose_body(self) -> ComposeResult:
        yield Input(placeholder="Type a prompt, or use a sample below…", id="prompt")
        yield PromptOptionsPanel(builtin_tools=True)
        with Horizontal(classes="actions"):
            yield Button("Send", variant="primary", id="send")
            yield Button("Stream", id="stream")
            yield Button("Async send", id="async")
            yield Button("Count tokens", id="count")
        with Horizontal(classes="actions"):
            yield Button("Sample prompt", id="sample")
            yield Button("Generate prompt", id="generate")
            yield Button("Model info", id="info")
            yield Button("Batch", id="batch")

    def _request(self) -> tuple[str, PromptOptions] | None:
        """The prompt and its options, or None after saying what is missing."""
        prompt = self.require_text(self.query_one("#prompt", Input).value, "a prompt")
        if prompt is None:
            return None
        try:
            options = self.query_one(PromptOptionsPanel).options()
        except ValueError as error:
            self.set_result("result", f"[yellow]{escape(str(error))}[/yellow]")
            return None
        if not self.require_ready():
            return None
        return prompt, options

    def _show(self, prompt: str, options: PromptOptions, answered: tuple[Any, dict]) -> None:
        """Show a result, and the files its built-in tools returned, which the
        worker saved."""
        result, saved = answered
        self.set_result(
            "result",
            f"{_answer(prompt, options, result.text)}\n\n{results.summary(result, saved)}",
        )

    @on(Button.Pressed, "#send")
    @on(Input.Submitted, "#prompt")
    def _send(self) -> None:
        request = self._request()
        if request is None:
            return
        prompt, options = request

        def call() -> Any:
            from ai_api_unified import AIFactory

            client = AIFactory.get_ai_completions_client()
            result = client.send_prompt_with_result(prompt, **options.call_kwargs())
            return result, builtin_tools.save_files(result)

        self.run_blocking(
            call,
            on_success=lambda result: self._show(prompt, options, result),
            description=f"Completions via {state.current_engine(CAPABILITY)}",
        )

    @on(Button.Pressed, "#async")
    def _send_async(self) -> None:
        request = self._request()
        if request is None:
            return
        prompt, options = request

        async def call() -> Any:
            from ai_api_unified import AIFactory

            # Building a client can check the model over the network.
            client = await asyncio.to_thread(AIFactory.get_ai_completions_client)
            if not client.capabilities.supports_async:
                return client.model_name
            result = await client.asend_prompt_with_result(prompt, **options.call_kwargs())
            return result, await asyncio.to_thread(builtin_tools.save_files, result)

        def show(value: Any) -> None:
            if isinstance(value, str):
                self.set_result(
                    "result",
                    f"[yellow]{escape(value)} has no async client (supports_async is "
                    "False). Pick another engine.[/yellow]",
                )
                return
            self._show(prompt, options, value)

        self.run_awaitable(
            call,
            on_success=show,
            description=f"asend_prompt_with_result via {state.current_engine(CAPABILITY)}",
        )

    @on(Button.Pressed, "#stream")
    def _stream(self) -> None:
        request = self._request()
        if request is None:
            return
        prompt, options = request
        # The library refuses to stream while PII redaction is on, since
        # redaction cannot span chunks. Checking first gives a clearer message.
        from ... import middleware_profile as mp

        if mp.read_profile().pii.enabled:
            self.set_result(
                "result",
                "[yellow]Streaming is unavailable while PII redaction is on. Turn it "
                "off on the Middleware screen to stream.[/yellow]",
            )
            return
        ignored = options.not_in_params()
        if ignored:
            self.app.notify(
                f"Stream ignores {', '.join(ignored)}: send_prompt_streaming has no "
                "argument for them.",
                severity="warning",
            )
        params = options.params()

        def open_stream():
            from ai_api_unified import AIFactory

            client = AIFactory.get_ai_completions_client()
            return client.send_prompt_streaming(prompt, other_params=params)

        description = f"Streaming via {state.current_engine(CAPABILITY)}"
        if options.builtin_tools:
            # With built-in tools, some engines send the whole answer at once.
            description += " (with built-in tools the answer can arrive in one piece)"

        def tools(stream: Any) -> str:
            # The stream reports its tools after the last piece, and also
            # when it ends in a refusal or a paused turn.
            return results.stream_summary(stream, builtin_tools.save_files(stream))

        self.run_streaming(
            open_stream,
            prefix=f"Prompt:\n{prompt}\n\nResponse:\n",
            description=description,
            after=tools,
        )

    @on(Button.Pressed, "#count")
    def _count(self) -> None:
        request = self._request()
        if request is None:
            return
        prompt, options = request
        params = options.params()

        def call() -> str:
            from ai_api_unified import AIFactory

            client = AIFactory.get_ai_completions_client()
            # Provider-side token counting is capability-gated: claude, and
            # Bedrock's non-open-weight models through CountTokens. Checking the
            # flag gives a clearer message than the library's exception.
            if not client.capabilities.supports_token_counting:
                return (
                    f"[yellow]{escape(client.model_name)} does not count tokens "
                    "(supports_token_counting is False). Try claude, or nova on "
                    "Bedrock.[/yellow]"
                )
            count = client.count_tokens(prompt, other_params=params)
            return (
                f"Prompt:\n{escape(prompt)}\n\nInput tokens, counted by the provider "
                f"without running the prompt: {count:,}"
            )

        self.run_blocking(
            call, description=f"Counting tokens via {state.current_engine(CAPABILITY)}"
        )

    @on(Button.Pressed, "#generate")
    def _on_generate(self) -> None:
        def fill(text: str) -> None:
            self.query_one("#prompt", Input).value = text
            self.set_result("result", f"Generated prompt (press Send to run it):\n\n{escape(text)}")

        self.generate_prompt("completion", fill)

    @on(Button.Pressed, "#sample")
    def _on_sample(self) -> None:
        options: list[tuple[str, Any]] = [(text, text) for text in samples.COMPLETION_PROMPTS]
        options += [
            (f"With a system prompt: {system[:40]}…", (system, user))
            for system, user in samples.SYSTEM_PROMPT_DEMOS
        ]
        if samples.sample_image_paths():
            options.append(("Describe a bundled picture", DESCRIBE_SAMPLE))
        self.app.push_screen(ChoiceModal("Pick a sample prompt", options), self._sample_chosen)

    def _sample_chosen(self, choice: Any) -> None:
        if choice is None:
            return
        panel = self.query_one(PromptOptionsPanel)
        if choice == DESCRIBE_SAMPLE:
            panel.attach(samples.sample_image_paths()[0])
            prompt = DESCRIBE_PROMPT
        elif isinstance(choice, tuple):
            system, prompt = choice
            panel.set_system_prompt(system)
        else:
            prompt = choice
        self.query_one("#prompt", Input).value = prompt
        self._send()

    @on(Button.Pressed, "#info")
    def _on_info(self) -> None:
        if not self.require_ready():
            return

        def call() -> str:
            from ai_api_unified import AIFactory

            client = AIFactory.get_ai_completions_client()
            models = ", ".join(AIFactory.list_completion_models(client))
            lines = [
                f"Model: {client.model_name}",
                f"Max context tokens: {client.max_context_tokens:,}",
            ]
            # Per-modality pricing and the model's lifecycle. The blended
            # price_per_1k_tokens is deprecated in favor of these split rates
            # and compute_completion_cost.
            pricing = client.capabilities.pricing
            if pricing is not None and pricing.token_rates is not None:
                rates = pricing.token_rates
                lines.append(
                    f"Pricing (per 1M tokens, {pricing.currency}): "
                    f"input ${rates.input_per_1m}, output ${rates.output_per_1m}"
                    + (
                        f", cached input ${rates.cached_input_per_1m}"
                        if rates.cached_input_per_1m is not None
                        else ""
                    )
                )
                example = client.compute_completion_cost(input_tokens=1_000, output_tokens=500)
                lines.append(
                    f"Example cost (1,000 in + 500 out): ${example:.6f} "
                    "(compute_completion_cost)"
                )
                lines.append(f"Pricing source: {pricing.source}")
            else:
                lines.append("Pricing: not in the library's pricing registry")
            info = _model_info(client.model_name)
            if info is not None:
                lifecycle = info.status.value
                if info.recommended_replacement:
                    lifecycle += f" (replacement: {info.recommended_replacement})"
                lines.append(f"Lifecycle: {lifecycle}")
            lines.append(f"Known models: {models}")
            return escape("\n".join(lines))

        self.run_blocking(
            call,
            description="Fetching model info",
        )

    @on(Button.Pressed, "#batch")
    def _on_batch(self) -> None:
        if not self.require_ready():
            return
        prompts = list(samples.COMPLETION_PROMPTS)
        prompt_by_id = {f"q{index}": prompt for index, prompt in enumerate(prompts, start=1)}
        self.set_result("result", "[dim]Submitting batch…[/dim]")

        def worker() -> None:
            import time

            try:
                from ai_api_unified import AIFactory

                client = AIFactory.get_ai_completions_client()
                # Only the claude engine implements batch.
                if not client.capabilities.supports_batch:
                    self.app.call_from_thread(
                        self.set_result,
                        "result",
                        f"[yellow]{escape(client.model_name)} does not support batch "
                        "completions (Message Batches). Switch completions to the "
                        "claude engine to try it.[/yellow]",
                    )
                    return
                from ai_api_unified import AIBatchRequestItem

                items = [
                    AIBatchRequestItem(custom_id=cid, prompt=prompt)
                    for cid, prompt in prompt_by_id.items()
                ]
                job = client.submit_batch(items)
                deadline = time.monotonic() + BATCH_TIMEOUT_SECONDS
                while not job.is_terminal:
                    self.app.call_from_thread(
                        self.set_result, "result", escape(_batch_status_text(job))
                    )
                    if time.monotonic() >= deadline:
                        self.app.call_from_thread(
                            self.set_result,
                            "result",
                            escape(
                                f"Batch {job.batch_id} is still processing after "
                                f"{BATCH_TIMEOUT_SECONDS:.0f}s (status {job.status.value}). "
                                "Batches finish server-side (up to ~24h); press Batch "
                                "again later to submit and poll a fresh one."
                            ),
                        )
                        return
                    time.sleep(BATCH_POLL_SECONDS)
                    job = client.get_batch(job)
                results = client.get_batch_results(job)
                self.app.call_from_thread(
                    self.set_result,
                    "result",
                    escape(_batch_results_text(job, results, prompt_by_id)),
                )
            except Exception as error:  # noqa: BLE001 - the error boundary for the batch
                self.app.call_from_thread(self.report_error, error, action="The batch")

        self.run_worker(worker, thread=True, exclusive=False, exit_on_error=False)
