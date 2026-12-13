"""Structured responses screen: a prompt and a JSON schema, both editable.

Send uses ``send_structured_output`` with the schema as ``response_schema``;
Async send awaits ``asend_structured_output``. Both return the parsed data, a
finish reason, and the envelope ``results.summary`` reads. strict_schema_prompt
is the older, prompt-engineered call: it adds the schema to the prompt and
parses the reply into an ``AIStructuredPrompt`` class.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Label, Static, TextArea

from ... import call_tags, results, state
from ...prompt_options import PromptOptions
from ...structured_schemas import PERSON, TEMPLATES, Template, prompt_class
from ..modals import ChoiceModal
from ..widgets import PromptOptionsPanel
from .base import CapabilityScreen

CAPABILITY = "completions"

#: The budget for the token-limit guard: below the library's 2,048 floor for
#: strict_schema_prompt, which refuses it before calling the provider.
GUARD_TOKENS = 64

#: What a call with no data means, by finish reason.
EMPTY_DATA = {
    "length": "The answer ran out of tokens before it finished. Raise max tokens.",
    "refusal": "The model declined to answer.",
}


def _value(item: Any) -> str:
    return str(getattr(item, "value", item))


def _schema_error(text: str) -> str | None:
    """Why the schema text is not a JSON object, or None."""
    try:
        schema = json.loads(text)
    except json.JSONDecodeError as error:
        return f"The schema is not valid JSON: {error.msg} (line {error.lineno})."
    if not isinstance(schema, dict):
        return "The schema must be a JSON object."
    return None


class StructuredScreen(CapabilityScreen):
    title_text = "Structured responses"
    subtitle_text = "Pick a template or write your own prompt and JSON schema."
    capability = CAPABILITY

    def compose_body(self) -> ComposeResult:
        with Horizontal(classes="actions"):
            yield Button("Template…", id="template")
            yield Button("Generate person text", id="generate")
            yield Static("", classes="field-label", id="template-name")
        yield Label("Prompt", classes="field-label")
        yield TextArea(id="prompt", classes="structured-prompt")
        yield Label("JSON schema", classes="field-label")
        yield TextArea(id="schema", classes="structured-schema")
        yield PromptOptionsPanel(turn=True)
        with Horizontal(classes="actions"):
            yield Button("Send", variant="primary", id="send")
            yield Button("Async send", id="async")
            yield Button("strict_schema_prompt", id="strict")
            yield Button("Token-limit guard", id="limit")

    def on_mount(self) -> None:
        self._load(PERSON)

    def _load(self, template: Template, text: str | None = None) -> None:
        self.query_one("#prompt", TextArea).load_text(template.prompt(text))
        self.query_one("#schema", TextArea).load_text(json.dumps(template.schema, indent=2))
        self.query_one("#template-name", Static).update(f"template: {template.name}")

    @on(Button.Pressed, "#template")
    def _pick_template(self) -> None:
        options = [(template.name, template) for template in TEMPLATES]

        def chosen(template: Template | None) -> None:
            if template is not None:
                self._load(template)

        self.app.push_screen(ChoiceModal("Pick a template", options), chosen)

    @on(Button.Pressed, "#generate")
    def _generate(self) -> None:
        self.generate_prompt("structured_text", lambda text: self._load(PERSON, text))

    # ── the request ──────────────────────────────────────────────────

    def _request(self) -> tuple[str, dict[str, Any], PromptOptions] | None:
        """The prompt, schema, and options, or None after saying what is wrong."""
        prompt = self.require_text(self.query_one("#prompt", TextArea).text, "a prompt")
        if prompt is None:
            return None
        schema_text = self.query_one("#schema", TextArea).text
        problem = _schema_error(schema_text)
        if problem is None:
            try:
                options = self.query_one(PromptOptionsPanel).options()
            except ValueError as error:
                problem = str(error)
        if problem is not None:
            self.set_result("result", f"[yellow]{escape(problem)}[/yellow]")
            return None
        if not self.require_ready():
            return None
        return prompt, json.loads(schema_text), options

    @staticmethod
    def _structured_kwargs(prompt: str, schema: dict, options: PromptOptions) -> dict:
        """Arguments for send_structured_output: images go in a user message,
        which takes the prompt's place."""
        kwargs = {
            "response_schema": schema,
            "system_prompt": options.system_prompt or None,
            **options.turn_kwargs(),
        }
        if options.images:
            kwargs["messages"] = [options.user_message(prompt)]
        else:
            kwargs["prompt"] = prompt
        return kwargs

    @staticmethod
    def _gate(client: Any, *, need_async: bool = False) -> str | None:
        """Why this engine cannot run the call, or None."""
        caps = client.capabilities
        if not caps.supports_structured_output:
            return (
                f"{client.model_name} has no native structured output "
                "(supports_structured_output is False). strict_schema_prompt still works."
            )
        if need_async and not caps.supports_async:
            return f"{client.model_name} has no async client (supports_async is False)."
        return None

    def _observed(self, method: str):
        return call_tags.observed(
            workflow_id="structured-output", tags={"screen": "structured", "method": method}
        )

    # ── native structured output ─────────────────────────────────────

    def _show(self, prompt: str, method: str, outcome: Any) -> None:
        """Render a result, a gate message (str), or a validation error."""
        from ai_api_unified import StructuredOutputValidationError

        head = f"Prompt:\n{escape(prompt)}\n\n"
        if isinstance(outcome, str):
            self.set_result("result", f"[yellow]{escape(outcome)}[/yellow]")
        elif isinstance(outcome, StructuredOutputValidationError):
            usage = outcome.usage
            tokens = f"{usage.output_tokens or 0} out tokens" if usage else "no usage reported"
            self.set_result(
                "result",
                f"{head}[yellow]The answer did not match the schema: "
                f"{escape(str(outcome))}[/yellow]\n"
                f"finish_reason {escape(outcome.finish_reason or 'unknown')} · {tokens}\n\n"
                f"Raw answer:\n{escape(outcome.raw_text or '(empty)')}",
            )
        else:
            reason = _value(outcome.finish_reason)
            data = (
                json.dumps(outcome.data, indent=2)
                if outcome.data is not None
                else EMPTY_DATA.get(reason, "No data.")
            )
            self.set_result(
                "result",
                f"{head}{method} → finish_reason {escape(reason)}\n\n"
                f"Data:\n{escape(data)}\n\n{results.summary(outcome)}",
            )

    @on(Button.Pressed, "#send")
    def _send(self) -> None:
        request = self._request()
        if request is None:
            return
        prompt, schema, options = request
        kwargs = self._structured_kwargs(prompt, schema, options)

        def call() -> Any:
            from ai_api_unified import AIFactory, StructuredOutputValidationError

            client = AIFactory.get_ai_completions_client()
            gate = self._gate(client)
            if gate:
                return gate
            try:
                with self._observed("send_structured_output"):
                    return client.send_structured_output(**kwargs)
            except StructuredOutputValidationError as error:
                return error

        self.run_blocking(
            call,
            on_success=lambda outcome: self._show(prompt, "send_structured_output", outcome),
            description=f"send_structured_output via {state.current_engine(CAPABILITY)}",
        )

    @on(Button.Pressed, "#async")
    def _send_async(self) -> None:
        request = self._request()
        if request is None:
            return
        prompt, schema, options = request
        kwargs = self._structured_kwargs(prompt, schema, options)

        async def call() -> Any:
            from ai_api_unified import AIFactory, StructuredOutputValidationError

            client = await asyncio.to_thread(AIFactory.get_ai_completions_client)
            gate = self._gate(client, need_async=True)
            if gate:
                return gate
            try:
                with self._observed("asend_structured_output"):
                    return await client.asend_structured_output(**kwargs)
            except StructuredOutputValidationError as error:
                return error

        self.run_awaitable(
            call,
            on_success=lambda outcome: self._show(prompt, "asend_structured_output", outcome),
            description=f"asend_structured_output via {state.current_engine(CAPABILITY)}",
        )

    # ── prompt-engineered structured output ──────────────────────────

    def _strict(self, *, max_tokens: int | None = None) -> None:
        request = self._request()
        if request is None:
            return
        prompt, schema, options = request
        unused = options.not_in_params(max_tokens_taken=True)
        if unused:
            self.app.notify(
                f"strict_schema_prompt ignores {', '.join(unused)}.", severity="warning"
            )
        budget = max_tokens or options.max_response_tokens or 2048
        params = options.params()

        def call() -> str:
            from ai_api_unified import AIFactory, StructuredResponseTokenLimitError

            client = AIFactory.get_ai_completions_client()
            try:
                answer = client.strict_schema_prompt(
                    prompt=prompt,
                    response_model=prompt_class(prompt, schema),
                    max_response_tokens=budget,
                    other_params=params,
                )
            except StructuredResponseTokenLimitError as error:
                return (
                    f"[yellow]The library refused a {budget}-token budget before "
                    f"calling the provider:[/yellow]\n\n{escape(str(error))}"
                )
            data = json.dumps(answer.model_dump(exclude={"prompt"}), indent=2)
            return (
                f"Prompt:\n{escape(prompt)}\n\nstrict_schema_prompt → parsed into "
                f"{type(answer).__name__}\n\nData:\n{escape(data)}"
            )

        self.run_blocking(
            call, description=f"strict_schema_prompt via {state.current_engine(CAPABILITY)}"
        )

    @on(Button.Pressed, "#strict")
    def _on_strict(self) -> None:
        self._strict()

    @on(Button.Pressed, "#limit")
    def _on_limit(self) -> None:
        self._strict(max_tokens=GUARD_TOKENS)
