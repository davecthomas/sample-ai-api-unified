"""Structured responses screen: schema-validated output and the token guard."""

from __future__ import annotations

import asyncio
import json

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button

from ... import call_tags, state
from ...structured_schemas import contact_extraction_class, trip_plan_class
from .base import CapabilityScreen

CAPABILITY = "completions"

# Per-call deadline for the async structured-output demo (library 2.14). Long
# enough for a real extraction, short enough that a wedged call gives up.
ASYNC_TIMEOUT_SECONDS = 60.0


def _finish(finish_reason) -> str:
    return str(getattr(finish_reason, "value", finish_reason))


class StructuredScreen(CapabilityScreen):
    title_text = "Structured responses"
    subtitle_text = (
        "Prompt-engineered strict_schema_prompt, and native send_structured_output "
        "sync or async (2.15)."
    )
    capability = CAPABILITY

    # Optional generated source text for contact extraction; None uses the
    # built-in example.
    _source_text: str | None = None

    def compose_body(self) -> ComposeResult:
        with Horizontal(classes="actions"):
            yield Button("Contact extraction", variant="primary", id="contact")
            yield Button("Trip plan", id="trip")
            yield Button("Generate source text", id="generate")
            yield Button("Token-limit guard", id="limit")
        with Horizontal(classes="actions"):
            yield Button("Structured output (native)", id="structured-output")
            yield Button("Structured output (async)", id="structured-async")

    def _run(self, response_class) -> None:
        if not self.require_ready():
            return
        prompt = response_class.get_prompt()

        def call() -> str:
            from ai_api_unified import AIFactory

            client = AIFactory.get_ai_completions_client()
            result = client.strict_schema_prompt(
                prompt=prompt,
                response_model=response_class,
                max_response_tokens=2048,
            )
            payload = json.dumps(result.model_dump(exclude={"prompt"}), indent=2)
            # Show the exact prompt sent alongside the validated response.
            return f"Prompt:\n{prompt}\n\nValidated response:\n{payload}"

        self.run_blocking(
            call,
            description=f"Structured response via {state.current_engine(CAPABILITY)}",
        )

    @on(Button.Pressed, "#contact")
    def _on_contact(self) -> None:
        self._run(contact_extraction_class(self._source_text))

    @on(Button.Pressed, "#trip")
    def _on_trip(self) -> None:
        self._run(trip_plan_class())

    @on(Button.Pressed, "#generate")
    def _on_generate(self) -> None:
        def fill(text: str) -> None:
            self._source_text = text
            self.set_result(
                "result",
                f"Generated source text (contact extraction will use it):\n\n{text}",
            )

        self.generate_prompt("structured_text", fill)

    # ── native structured output (sync + async) ──────────────────────

    def _observed(self, demo: str):
        """The observability context for one structured-output call. Its tags
        ride along on the events the call emits."""
        return call_tags.observed(
            workflow_id="structured-output", tags={"screen": "structured", "demo": demo}
        )

    def _structured_gate(self, client, *, need_async: bool = False) -> str | None:
        """A yellow message if the engine can't run this call, else None."""
        caps = client.capabilities
        if not caps.supports_structured_output:
            return (
                f"{escape(client.model_name)} does not support native structured output "
                "(supports_structured_output is False). Try claude, openai, "
                "openai-responses, google-gemini, or a Claude 4.5+ model on Bedrock."
            )
        if need_async and not caps.supports_async:
            return (
                f"{escape(client.model_name)} has no async client (supports_async is "
                "False). Pick another engine."
            )
        return None

    def _show_structured(self, payload: dict) -> None:
        if "unsupported" in payload:
            self.set_result("result", f"[yellow]{payload['unsupported']}[/yellow]")
            return
        result = payload["result"]
        usage = result.usage
        data = (
            json.dumps(result.data, indent=2)
            if result.data is not None
            else "(none — data is None on length/refusal; see finish_reason)"
        )
        body = (
            f"Prompt:\n{payload['prompt']}\n\n"
            f"{payload['method']} → finish_reason={_finish(result.finish_reason)}\n"
            f"tokens: {usage.input_tokens or 0} in / {usage.output_tokens or 0} out\n\n"
            f"Parsed data:\n{data}"
        )
        rendered = escape(body)
        if payload.get("note"):
            rendered += f"\n\n[dim]— {escape(payload['note'])}[/dim]"
        self.set_result("result", rendered)

    @on(Button.Pressed, "#structured-output")
    def _on_structured_output(self) -> None:
        """Native single-shot extraction: prose in, a parsed dict out, with a
        normalized finish_reason and token usage — distinct from the older,
        prompt-engineered strict_schema_prompt above."""
        if not self.require_ready():
            return

        def call() -> dict:
            from ai_api_unified import AIFactory

            client = AIFactory.get_ai_completions_client()
            gate = self._structured_gate(client)
            if gate:
                return {"unsupported": gate}
            model = contact_extraction_class(self._source_text)
            with self._observed("send_structured_output"):
                result = client.send_structured_output(
                    prompt=model.get_prompt(),
                    response_model=model,
                    max_response_tokens=2048,
                )
            return {
                "result": result,
                "prompt": model.get_prompt(),
                "method": "send_structured_output",
            }

        self.run_blocking(
            call,
            on_success=self._show_structured,
            description=f"send_structured_output via {state.current_engine(CAPABILITY)}",
        )

    @on(Button.Pressed, "#structured-async")
    def _on_structured_async(self) -> None:
        """The async variant (library 2.14/2.15): asend_structured_output
        awaited on Textual's own event loop, with a per-call timeout."""
        if not self.require_ready():
            return

        async def call() -> dict:
            from ai_api_unified import AIFactory

            client = await asyncio.to_thread(AIFactory.get_ai_completions_client)
            gate = self._structured_gate(client, need_async=True)
            if gate:
                return {"unsupported": gate}
            model = contact_extraction_class(self._source_text)
            with self._observed("asend_structured_output"):
                result = await client.asend_structured_output(
                    prompt=model.get_prompt(),
                    response_model=model,
                    max_response_tokens=2048,
                    request_timeout_seconds=ASYNC_TIMEOUT_SECONDS,
                )
            return {
                "result": result,
                "prompt": model.get_prompt(),
                "method": "asend_structured_output",
                "note": (
                    "awaited on the event loop via asend_structured_output "
                    f"(request_timeout_seconds={ASYNC_TIMEOUT_SECONDS})"
                ),
            }

        self.run_awaitable(
            call,
            on_success=self._show_structured,
            description=f"asend_structured_output via {state.current_engine(CAPABILITY)}",
        )

    @on(Button.Pressed, "#limit")
    def _on_limit(self) -> None:
        """Show the library rejecting an undersized token budget."""
        if not self.require_ready():
            return

        def call() -> str:
            from ai_api_unified import AIFactory, StructuredResponseTokenLimitError

            client = AIFactory.get_ai_completions_client()
            try:
                client.strict_schema_prompt(
                    prompt="anything",
                    response_model=contact_extraction_class(),
                    max_response_tokens=64,
                )
            except StructuredResponseTokenLimitError as exc:
                return f"Library rejected the undersized budget:\n\n{exc}"
            return "Expected a StructuredResponseTokenLimitError but the call succeeded."

        self.run_blocking(
            call,
            description="Token-limit guard rail",
        )
