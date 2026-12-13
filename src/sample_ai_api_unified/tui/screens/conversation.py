"""Conversation screen: multi-turn chat, a tool-use loop, and async.

``send_conversation`` sends one turn and returns an ``AITurnResult``: text,
tool calls, a finish reason, usage, and the envelope ``results.summary``
reads. The caller owns the history: ``extend_messages_with_turn`` appends a
turn, and ``build_tool_result_message`` answers a tool call.
``asend_conversation`` is the async twin, awaited on Textual's event loop.

Chat turns take the options panel, built-in tools included. A turn whose
finish reason is ``paused`` (Claude stopped a long built-in tool run) resumes
with Continue, which sends the history again with no new message. A
fail-fast turn adds ``request_timeout_seconds`` and the reserved
``retry_policy`` provider option, so one call gets a single attempt. The
failover demo sends to a model id that does not exist, with a Gemini
fallback, so a real 404 moves the request down the chain.
"""

from __future__ import annotations

from functools import partial

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Input

from ... import fallback, results, state
from ...prompt_options import PromptOptions
from ..widgets import PromptOptionsPanel
from .base import CapabilityScreen

# send_conversation is a method on the completions client, so this screen gates
# on the completions engine like the other completion-backed screens.
CAPABILITY = "completions"

SYSTEM_PROMPT = "You are a concise, friendly assistant. Keep replies to a few sentences."
TOOL_SYSTEM_PROMPT = (
    "You are a support agent. Use the lookup_ticket tool when asked about a ticket."
)
SAMPLE_MESSAGE = "In two sentences, what is a Merkle tree and why is it useful?"
TOOL_DEMO_MESSAGE = "Summarize the status of ticket VL-123 in one sentence."
MAX_TOOL_ITERATIONS = 4
MAX_RESPONSE_TOKENS = 1024

# "Fail fast" turn: a per-call deadline plus the per-call retry override
# provider_options is the engine-specific escape hatch and
# reserves "retry_policy", so one call can opt out of the engine's built-in
# backoff without changing COMPLETIONS_RETRY_POLICY for the whole app.
FAIL_FAST_TIMEOUT_SECONDS = 10.0

# Failover demo: a primary model id no provider serves, so the
# request fails with a real 404 (fallback_reason MODEL_UNAVAILABLE). That reason
# is off by default, so the demo turns it on for this one client.
FAILOVER_DEMO_MODEL = "no-such-model-failover-demo"
# The factory checks every configured model when it builds a client and
# refuses a primary the provider reports missing, so the demo's client would
# never be built. This per-call models document turns the check off for the
# demo's client only.
FAILOVER_DEMO_CONFIG = {"model_check": {"mode": "off"}}

# A tiny, safe, deterministic "backend" for the tool-use demo. The model decides
# when to call the tool; the app executes it locally and feeds the result back.
_TICKETS: dict[str, dict[str, str]] = {
    "VL-123": {"status": "in progress", "assignee": "Dana", "priority": "high"},
    "VL-200": {"status": "done", "assignee": "Rell", "priority": "low"},
    "VL-777": {"status": "blocked", "assignee": "Sam", "priority": "medium"},
}


def _lookup_ticket(ticket_id: str) -> dict:
    key = ticket_id.strip().upper()
    ticket = _TICKETS.get(key)
    if ticket is None:
        return {"error": f"no ticket {key!r}", "known": sorted(_TICKETS)}
    return {"ticket_id": key, **ticket}


def _finish(finish_reason) -> str:
    """Normalized finish reason as its plain string (``complete``/``tool_use``…)."""
    return str(getattr(finish_reason, "value", finish_reason))


def _usage(turn) -> str:
    u = turn.usage
    return f"{u.input_tokens or 0} in / {u.output_tokens or 0} out"


class ConversationScreen(CapabilityScreen):
    title_text = "Conversation (chat / tools / async)"
    subtitle_text = (
        "Multi-turn chat via send_conversation, a caller-owned tool loop, and an async turn."
    )
    capability = CAPABILITY

    def __init__(self) -> None:
        super().__init__()
        # The API message list keeps engine-shaped turns for replay; the
        # transcript keeps plain text for display. Committed only on a
        # successful turn, so a failed turn never leaves an orphan user message.
        self._messages: list = []
        self._transcript: list = []
        # One turn at a time: turns mutate shared history, so overlapping turns
        # would interleave and corrupt it.
        self._busy = False
        # The last turn's finish reason was "paused"; Continue resumes it.
        self._paused = False

    def compose_body(self) -> ComposeResult:
        yield Input(placeholder="Your message…", id="message")
        yield PromptOptionsPanel(turn=True, builtin_tools=True)
        with Horizontal(classes="actions"):
            yield Button("Send turn", variant="primary", id="send")
            yield Button("Async turn", id="async")
            yield Button("Fail-fast turn", id="failfast")
            yield Button("Continue", id="continue")
        with Horizontal(classes="actions"):
            yield Button("Tool-use demo", id="tool")
            yield Button("Failover demo", id="failover")
            yield Button("Sample", id="sample")
            yield Button("Reset", id="reset")

    # ── gating helpers ───────────────────────────────────────────────

    def _pii_blocked(self) -> bool:
        """send_conversation raises while PII redaction is on (replayed turn
        content is opaque and can't be redacted), so pre-check like streaming."""
        from ... import middleware_profile as mp

        if mp.read_profile().pii.enabled:
            self.set_result(
                "result",
                "[yellow]Conversation turns are unavailable while PII redaction is "
                "enabled — replayed turn content is opaque and can't be redacted. "
                "Disable it on the Middleware screen.[/yellow]",
            )
            return True
        return False

    def _can_start(self) -> bool:
        """Shared entry gate for every action: completions ready, not mid-turn,
        PII off. Engine capability (tool use / async) is checked in the worker,
        where the client is built."""
        if not self.require_ready():
            return False
        if self._busy:
            self.set_result("result", "[yellow]A turn is already running.[/yellow]")
            return False
        return not self._pii_blocked()

    def _engine_gate(self, client, *, need_async: bool = False) -> str | None:
        """A yellow message if the engine can't run a conversation turn, else None.
        send_conversation requires tool-use support even without tools."""
        caps = client.capabilities
        if not caps.supports_tool_use:
            return (
                f"{escape(client.model_name)} does not support conversation turns "
                "(send_conversation requires supports_tool_use, which is False). Switch "
                "completions to claude, openai, openai-responses, google-gemini, or a "
                "Nova/Claude model on Bedrock."
            )
        if need_async and not caps.supports_async:
            return (
                f"{escape(client.model_name)} has no async client (supports_async is "
                "False). Pick another engine."
            )
        return None

    def _render_transcript(self, turn, note: str = "") -> str:
        lines = []
        for role, text in self._transcript:
            label = "You" if role == "you" else "Assistant"
            lines.append(f"[b]{label}:[/b] {escape(text)}")
        body = "\n\n".join(lines)
        body += f"\n\n[dim]finish {escape(_finish(turn.finish_reason))}"
        if note:
            body += f" · {escape(note)}"
        body += f"[/dim]\n{results.summary(turn)}"
        if self._paused:
            body += (
                "\n\n[yellow]The provider paused a long built-in tool run. Press "
                "Continue to resume it.[/yellow]"
            )
        return body

    def _render_tool_steps(self, steps: list) -> str:
        blocks = ["[b]Tool-use loop[/b] — send_conversation with a lookup_ticket tool:\n"]
        for step in steps:
            if step[0] == "turn":
                turn = step[1]
                if turn.text:
                    blocks.append(f"[b]Assistant:[/b] {escape(turn.text)}")
                for call in turn.tool_calls:
                    blocks.append(
                        f"[cyan]→ tool call[/cyan] {escape(call.name)}({escape(str(call.input))}) "
                        f"[dim]id={escape(str(call.id))}[/dim]"
                    )
                blocks.append(
                    f"[dim]finish={escape(_finish(turn.finish_reason))} · {_usage(turn)}[/dim]"
                )
            else:  # ("tool", call, output)
                _tag, call, output = step
                blocks.append(
                    f"[green]← tool result[/green] {escape(call.name)} → {escape(str(output))}"
                )
        return "\n\n".join(blocks)

    # ── chat turn (sync or async, one shared worker) ─────────────────

    @on(Button.Pressed, "#send")
    def _on_send(self) -> None:
        self._start_turn(use_async=False)

    @on(Input.Submitted, "#message")
    def _on_submit(self) -> None:
        self._start_turn(use_async=False)

    @on(Button.Pressed, "#async")
    def _on_async(self) -> None:
        self._start_turn(use_async=True)

    @on(Button.Pressed, "#failfast")
    def _on_failfast(self) -> None:
        self._start_turn(use_async=False, fail_fast=True)

    @on(Button.Pressed, "#continue")
    def _on_continue(self) -> None:
        if not self._paused:
            self.set_result(
                "result", "[yellow]Nothing to continue: the last turn was not paused.[/yellow]"
            )
            return
        self._start_turn(use_async=False, resume=True)

    def _start_turn(
        self, *, use_async: bool, fail_fast: bool = False, resume: bool = False
    ) -> None:
        message = self.query_one("#message", Input).value
        if not resume and self.require_text(message, "a message") is None:
            return
        try:
            options = self.query_one(PromptOptionsPanel).options()
        except ValueError as error:
            self.set_result("result", f"[yellow]{escape(str(error))}[/yellow]")
            return
        if not self._can_start():
            return
        self._busy = True
        self.set_result("result", "[dim]Sending turn…[/dim]")
        self.run_worker(
            self._turn_worker(message, options, use_async, fail_fast, resume),
            exclusive=False,
            exit_on_error=False,
        )

    async def _turn_worker(
        self, message: str, options: PromptOptions, use_async: bool, fail_fast: bool, resume: bool
    ) -> None:
        import asyncio

        from ai_api_unified import RETRY_POLICY_NONE, AIFactory

        try:
            # Building a client can check the model over the network.
            client = await asyncio.to_thread(AIFactory.get_ai_completions_client)
            gate = self._engine_gate(client, need_async=use_async)
            if gate:
                self.set_result("result", f"[yellow]{gate}[/yellow]")
                return
            kwargs = {"max_response_tokens": MAX_RESPONSE_TOKENS, **options.turn_kwargs()}
            note = ""
            if fail_fast:
                # A per-call deadline and the reserved retry_policy option give
                # this call a single attempt; COMPLETIONS_RETRY_POLICY is untouched.
                kwargs["request_timeout_seconds"] = FAIL_FAST_TIMEOUT_SECONDS
                kwargs["provider_options"] = {
                    **kwargs.get("provider_options", {}),
                    client.PROVIDER_OPTION_RETRY_POLICY: RETRY_POLICY_NONE,
                }
                note = f"one attempt, {FAIL_FAST_TIMEOUT_SECONDS:g}s timeout"
            elif use_async:
                note = "awaited via asend_conversation"
            elif resume:
                note = "resumed with no new message"
            system_prompt = options.system_prompt or SYSTEM_PROMPT
            # Work on a copy, so a failed turn leaves the history as it was.
            messages = list(self._messages)
            if not resume:
                messages.append(options.user_message(message))
            if use_async:
                turn = await client.asend_conversation(system_prompt, messages, **kwargs)
            else:
                turn = await asyncio.to_thread(
                    partial(client.send_conversation, system_prompt, messages, **kwargs)
                )
            client.extend_messages_with_turn(messages, turn)
            self._messages = messages
            if not resume:
                images = f" (+{len(options.images)} image)" if options.images else ""
                self._transcript.append(("you", message + images))
                self.query_one("#message", Input).value = ""
            self._transcript.append(("assistant", turn.text or ""))
            self._paused = _finish(turn.finish_reason) == "paused"
            self.set_result("result", self._render_transcript(turn, note=note))
        except Exception as error:  # noqa: BLE001 - the error boundary for the turn
            self.report_error(error, action="The conversation turn")
        finally:
            self._busy = False

    # ── tool-use demo (self-contained loop, own message list) ────────

    @on(Button.Pressed, "#tool")
    def _on_tool(self) -> None:
        if not self._can_start():
            return
        self._busy = True
        self.set_result("result", "[dim]Running the tool-use loop…[/dim]")
        self.run_worker(self._tool_worker(), exclusive=False, exit_on_error=False)

    async def _tool_worker(self) -> None:
        import asyncio

        from ai_api_unified import AiFallbackCompletions, AIFactory, AITool

        try:
            # Building a client can check the model over the network.
            client = await asyncio.to_thread(AIFactory.get_ai_completions_client)
            gate = self._engine_gate(client)
            if gate:
                self.set_result("result", f"[yellow]{gate}[/yellow]")
                return

            def run_loop() -> list:
                tools = [
                    AITool(
                        name="lookup_ticket",
                        description="Look up a support ticket by its id.",
                        input_schema={
                            "type": "object",
                            "properties": {"ticket_id": {"type": "string"}},
                            "required": ["ticket_id"],
                            # Strict tools must close the object: Anthropic and
                            # OpenAI's strict mode both refuse it otherwise.
                            "additionalProperties": False,
                        },
                        strict=True,
                    )
                ]
                messages = [{"role": "user", "content": TOOL_DEMO_MESSAGE}]
                steps: list = []
                for _ in range(MAX_TOOL_ITERATIONS):
                    turn = client.send_conversation(
                        TOOL_SYSTEM_PROMPT, messages, tools=tools, max_response_tokens=1024
                    )
                    steps.append(("turn", turn))
                    if turn.finish_reason != "tool_use":
                        break
                    client.extend_messages_with_turn(messages, turn)
                    for tool_call in turn.tool_calls:
                        output = _lookup_ticket(str(tool_call.input.get("ticket_id", "")))
                        steps.append(("tool", tool_call, output))
                        # A fallback client shapes the tool result for the engine
                        # that produced this history, which messages= tells it.
                        shape = (
                            {"messages": messages}
                            if isinstance(client, AiFallbackCompletions)
                            else {}
                        )
                        messages.append(
                            client.build_tool_result_message(
                                tool_call_id=tool_call.id,
                                result=output,
                                is_error="error" in output,
                                **shape,
                            )
                        )
                return steps

            steps = await asyncio.to_thread(run_loop)
            self.set_result("result", self._render_tool_steps(steps) + fallback.route_note(client))
        except Exception as error:  # noqa: BLE001 - the error boundary for the tool loop
            self.report_error(error, action="The tool-use demo")
        finally:
            self._busy = False

    # ── failover demo (own client and message list) ──────────────────

    @on(Button.Pressed, "#failover")
    def _on_failover(self) -> None:
        if not self._can_start():
            return
        from ... import catalog

        if not catalog.provider_configured(catalog.PROVIDERS["google"]):
            self.set_result(
                "result",
                "[yellow]The failover demo falls back to Gemini. Configure Google "
                "Gemini on the Providers screen first.[/yellow]",
            )
            return
        self._busy = True
        self.set_result("result", "[dim]Sending to a missing model; watch it fail over…[/dim]")
        self.run_worker(self._failover_worker(), exclusive=False, exit_on_error=False)

    async def _failover_worker(self) -> None:
        import asyncio

        from ai_api_unified import DEFAULT_FALLBACK_REASONS, AIFactory, AiFallbackReason

        engine = state.current_engine(CAPABILITY)
        try:
            client = await asyncio.to_thread(
                AIFactory.get_ai_completions_client,
                completions_engine=engine,
                model_name=FAILOVER_DEMO_MODEL,
                fallbacks=[(fallback.GEMINI_FALLBACK_ENGINE, fallback.GEMINI_FALLBACK_MODEL)],
                fallback_on={*DEFAULT_FALLBACK_REASONS, AiFallbackReason.MODEL_UNAVAILABLE},
                config=FAILOVER_DEMO_CONFIG,
            )
            message = self.query_one("#message", Input).value.strip() or SAMPLE_MESSAGE
            turn = await asyncio.to_thread(
                partial(
                    client.send_conversation,
                    SYSTEM_PROMPT,
                    [{"role": "user", "content": message}],
                    max_response_tokens=1024,
                )
            )
            chain = " → ".join(escape(c.label) for c in client.candidates)
            served = f"{turn.provider_engine}:{turn.model_name}"
            self.set_result(
                "result",
                "[b]Failover demo[/b] — AiFallbackCompletions with "
                f"fallback_on including model_unavailable\n"
                f"chain: {chain}\n\n"
                f"[b]You:[/b] {escape(message)}\n\n"
                f"[b]Assistant:[/b] {escape(turn.text or '')}\n\n"
                f"[dim]finish={escape(_finish(turn.finish_reason))} · tokens {_usage(turn)}[/dim]\n"
                f"[green]served by {escape(served)}[/green] "
                "(turn.provider_engine / turn.model_name). The failover is logged as "
                "ai_fallback_event=failover on "
                "ai_api_unified.completions.ai_fallback_completions.",
            )
        except Exception as error:  # noqa: BLE001 - the error boundary for the demo
            self.report_error(error, action="The failover demo")
        finally:
            self._busy = False

    # ── sample / reset ───────────────────────────────────────────────

    @on(Button.Pressed, "#sample")
    def _on_sample(self) -> None:
        self.query_one("#message", Input).value = SAMPLE_MESSAGE

    @on(Button.Pressed, "#reset")
    def _on_reset(self) -> None:
        self._messages = []
        self._transcript = []
        self._paused = False
        self.query_one("#message", Input).value = ""
        self.set_result("result", "[dim]Conversation cleared.[/dim]")
