"""Conversation screen: multi-turn chat, streaming, a tool-use loop, and async.

``send_conversation`` sends one turn and returns an ``AITurnResult``: text,
tool calls, a finish reason, usage, and the envelope ``results.summary``
reads. The caller owns the history: ``extend_messages_with_turn`` appends a
turn, and ``build_tool_result_message`` answers a tool call.
``asend_conversation`` is the async twin, awaited on Textual's event loop.
``send_conversation_streaming`` sends the same turn and yields its text as the
model writes it, then one last event carrying the finished ``AITurnResult``.
Stop closes the stream; the library prices a stopped turn from the tokens it
estimates were used, and the history leaves it out.

Chat turns and the tool-use demo take the options panel, built-in tools
included. Two kinds of turn wait for the user:

- A turn whose finish reason is ``paused``: Claude stopped a long built-in
  tool run. Continue sends the history again with no new message.
- A turn that asks to call a tool on an MCP server, when the server's
  settings require approval. Approve or Deny answers it.

Both offer the same built-in tools again, since a Claude turn that ran code
keeps its sandbox files only then. A fail-fast turn adds
``request_timeout_seconds`` and the reserved ``retry_policy`` provider
option, so one call gets a single attempt. The failover demo sends to a model
id that does not exist, with a Gemini fallback, so a real 404 moves the
request down the chain.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Input

from ... import builtin_tools, fallback, results, state
from ...prompt_options import PromptOptions
from ..widgets import PromptOptionsPanel
from .base import STOPPED_COST_NOTE, CapabilityScreen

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

# How a chat turn is sent: send_conversation, asend_conversation,
# send_conversation_streaming, or send_conversation with a single attempt.
TurnMode = Literal["send", "async", "stream", "fail-fast"]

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


@dataclass
class _Pending:
    """A turn the user answers before the conversation goes on."""

    #: The built-in tools the turn offered, to offer again.
    builtin_tools: list[Any]
    #: Requests to approve an MCP tool call. Empty for a paused turn.
    approvals: list[Any] = field(default_factory=list)


@dataclass
class _Streamed:
    """What a streamed turn has shown so far."""

    #: The new message, or None when the turn answers a waiting one.
    you: str | None
    #: The model's reasoning, on engines that stream it.
    thinking: str = ""
    text: str = ""


def _tool_result(client, messages: list, tool_call_id: str, result: Any, **kwargs) -> dict:
    """A tool result message for ``messages``."""
    from ai_api_unified import AiFallbackCompletions

    # A fallback client shapes the tool result for the engine that produced
    # this history, which messages= tells it.
    shape = {"messages": messages} if isinstance(client, AiFallbackCompletions) else {}
    return client.build_tool_result_message(
        tool_call_id=tool_call_id, result=result, **kwargs, **shape
    )


def _finish(finish_reason) -> str:
    """Normalized finish reason as its plain string (``complete``/``tool_use``…)."""
    return str(getattr(finish_reason, "value", finish_reason))


def _usage(turn) -> str:
    u = turn.usage
    return f"{u.input_tokens or 0} in / {u.output_tokens or 0} out"


class ConversationScreen(CapabilityScreen):
    title_text = "Conversation (chat / stream / tools / async)"
    subtitle_text = (
        "Multi-turn chat via send_conversation, a streamed turn, a caller-owned tool loop, "
        "and an async turn."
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
        # The last turn waits for Continue, Approve, or Deny.
        self._pending: _Pending | None = None

    def compose_body(self) -> ComposeResult:
        yield Input(placeholder="Your message…", id="message")
        yield PromptOptionsPanel(turn=True, builtin_tools=True)
        with Horizontal(classes="actions"):
            yield Button("Send turn", variant="primary", id="send")
            yield Button("Stream turn", id="stream")
            yield self.stop_button()
            yield Button("Async turn", id="async")
            yield Button("Fail-fast turn", id="failfast")
        pending = Horizontal(
            Button("Continue", variant="primary", id="continue"),
            Button("Approve", variant="success", id="approve"),
            Button("Deny", variant="error", id="deny"),
            classes="actions",
            id="pending-actions",
        )
        pending.display = False
        yield pending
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

    def _history(self, extra: tuple = ()) -> str:
        """The transcript, then ``extra`` lines not yet in it, as markup."""
        lines = []
        for role, text in [*self._transcript, *extra]:
            if role == "note":
                lines.append(f"[dim]{escape(text)}[/dim]")
                continue
            label = "You" if role == "you" else "Assistant"
            lines.append(f"[b]{label}:[/b] {escape(text)}")
        return "\n\n".join(lines)

    def _render_streamed(self, streamed: _Streamed, *, cursor: bool) -> str:
        """A streamed turn so far: the history, the new message, any reasoning
        the engine streams, and the answer text."""
        extra = [("you", streamed.you)] if streamed.you else []
        body = self._history(tuple(extra))
        if streamed.thinking:
            body += f"\n\n[dim]Thinking: {escape(streamed.thinking)}[/dim]"
        body += f"\n\n[b]Assistant:[/b] {escape(streamed.text)}"
        return body + (" [dim]▌[/dim]" if cursor else "")

    def _render_transcript(self, turn, note: str = "", saved: dict | None = None) -> str:
        body = self._history()
        body += f"\n\n[dim]finish {escape(_finish(turn.finish_reason))}"
        if note:
            body += f" · {escape(note)}"
        body += f"[/dim]\n{results.summary(turn, saved)}"
        if self._pending is not None and self._pending.approvals:
            asks = "\n".join(
                f"  {escape(results.call_text(call.input))}" for call in self._pending.approvals
            )
            body += (
                "\n\n[yellow]The model asks to call a tool on an MCP server:[/yellow]\n"
                f"{asks}\n[yellow]Approve or Deny it.[/yellow]"
            )
        elif self._pending is not None:
            body += (
                "\n\n[yellow]The provider paused a long built-in tool run. Press "
                "Continue to resume it.[/yellow]"
            )
        return body

    def _show_pending(self) -> None:
        """Show the actions the last turn waits for, if any."""
        pending = self._pending
        self.query_one("#pending-actions").display = pending is not None
        approving = pending is not None and bool(pending.approvals)
        self.query_one("#continue").display = not approving
        self.query_one("#approve").display = approving
        self.query_one("#deny").display = approving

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
        self._start_turn("send")

    @on(Input.Submitted, "#message")
    def _on_submit(self) -> None:
        self._start_turn("send")

    @on(Button.Pressed, "#stream")
    def _on_stream(self) -> None:
        self._start_turn("stream")

    @on(Button.Pressed, "#async")
    def _on_async(self) -> None:
        self._start_turn("async")

    @on(Button.Pressed, "#failfast")
    def _on_failfast(self) -> None:
        self._start_turn("fail-fast")

    @on(Button.Pressed, "#continue")
    def _on_continue(self) -> None:
        self._start_turn("send", resume=True)

    @on(Button.Pressed, "#approve")
    def _on_approve(self) -> None:
        self._start_turn("send", resume=True, approve=True)

    @on(Button.Pressed, "#deny")
    def _on_deny(self) -> None:
        self._start_turn("send", resume=True, approve=False)

    def _start_turn(self, how: TurnMode, *, resume: bool = False, approve: bool = False) -> None:
        """Send a turn. ``resume`` answers the turn that waits instead of
        sending a new message: ``approve`` is the answer to an MCP request."""
        message = self.query_one("#message", Input).value
        if resume and self._pending is None:
            return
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
        pending = self._pending if resume else None
        self.run_worker(
            self._turn_worker(message, options, how, pending, approve),
            exclusive=False,
            exit_on_error=False,
        )

    async def _turn_worker(
        self,
        message: str,
        options: PromptOptions,
        how: TurnMode,
        pending: _Pending | None,
        approve: bool,
    ) -> None:
        from ai_api_unified import RETRY_POLICY_NONE, AIFactory

        streamed: _Streamed | None = None
        try:
            # Building a client can check the model over the network.
            client = await asyncio.to_thread(AIFactory.get_ai_completions_client)
            gate = self._engine_gate(client, need_async=how == "async")
            if gate:
                self.set_result("result", f"[yellow]{gate}[/yellow]")
                return
            kwargs = {"max_response_tokens": MAX_RESPONSE_TOKENS, **options.turn_kwargs()}
            note = ""
            if how == "fail-fast":
                # A per-call deadline and the reserved retry_policy option give
                # this call a single attempt; COMPLETIONS_RETRY_POLICY is untouched.
                kwargs["request_timeout_seconds"] = FAIL_FAST_TIMEOUT_SECONDS
                kwargs["provider_options"] = {
                    **kwargs.get("provider_options", {}),
                    client.PROVIDER_OPTION_RETRY_POLICY: RETRY_POLICY_NONE,
                }
                note = f"one attempt, {FAIL_FAST_TIMEOUT_SECONDS:g}s timeout"
            elif how == "async":
                note = "awaited via asend_conversation"
            elif how == "stream":
                note = "streamed via send_conversation_streaming"
            system_prompt = options.system_prompt or SYSTEM_PROMPT
            # Work on a copy, so a failed turn leaves the history as it was.
            messages = list(self._messages)
            images = f" (+{len(options.images)} image)" if options.images else ""
            if pending is None:
                messages.append(options.user_message(message))
            else:
                # Offer the waiting turn's tools again, whatever the panel
                # says now: a Claude turn that ran code keeps its sandbox only then.
                kwargs.pop("builtin_tools", None)
                if pending.builtin_tools:
                    kwargs["builtin_tools"] = pending.builtin_tools
                note = "resumed with no new message"
                for call in pending.approvals:
                    # OpenAI approves only {"approve": true}.
                    answer = _tool_result(client, messages, call.id, {"approve": approve})
                    messages.append(answer)
            if how == "async":
                turn = await client.asend_conversation(system_prompt, messages, **kwargs)
            elif how == "stream":
                streamed = _Streamed(you=message + images if pending is None else None)
                stop = self.start_stoppable()
                turn = await asyncio.to_thread(
                    self._stream_turn, client, system_prompt, messages, kwargs, streamed, stop
                )
                if turn is None:
                    self.set_result(
                        "result",
                        self._render_streamed(streamed, cursor=False)
                        + "\n\n[dim]— stopped; the turn is not added to the history[/dim]"
                        + f"\n[dim]{STOPPED_COST_NOTE}[/dim]",
                    )
                    return
            else:
                turn = await asyncio.to_thread(
                    partial(client.send_conversation, system_prompt, messages, **kwargs)
                )
            client.extend_messages_with_turn(messages, turn)
            self._messages = messages
            if pending is None:
                self._transcript.append(("you", message + images))
                self.query_one("#message", Input).value = ""
            elif pending.approvals:
                verdict = "Approved" if approve else "Denied"
                self._transcript.append(("note", f"{verdict} the MCP tool call."))
            if turn.text:
                self._transcript.append(("assistant", turn.text))
            approvals = [call for call in turn.tool_calls if builtin_tools.asks_approval(call)]
            if approvals or _finish(turn.finish_reason) == "paused":
                self._pending = _Pending(kwargs.get("builtin_tools") or [], approvals)
            else:
                self._pending = None
            saved = await asyncio.to_thread(builtin_tools.save_files, turn)
            self._show_pending()
            self.set_result("result", self._render_transcript(turn, note=note, saved=saved))
        except Exception as error:  # noqa: BLE001 - the error boundary for the turn
            # A stream can fail after some text: keep that text above the error.
            above = (
                self._render_streamed(streamed, cursor=False)
                if streamed and (streamed.text or streamed.thinking)
                else ""
            )
            self.report_error(error, action="The conversation turn", above=above)
        finally:
            self._busy = False
            if how == "stream":
                self.end_stoppable()

    def _stream_turn(
        self,
        client,
        system_prompt: str,
        messages: list,
        kwargs: dict,
        streamed: _Streamed,
        stop: threading.Event,
    ) -> Any:
        """Send a turn with ``send_conversation_streaming`` on a worker thread,
        showing its text as it arrives, and return the finished turn, or None
        when ``stop`` ended the stream first. Tool calls arrive whole on the
        last event's ``turn``."""
        turn = None
        stream = client.send_conversation_streaming(system_prompt, messages, **kwargs)
        for event in stream:
            if event.turn is not None:
                turn = event.turn
            elif stop.is_set():
                stream.close()
                break
            else:
                streamed.thinking += event.thinking or ""
                streamed.text += event.text or ""
                self.app.call_from_thread(
                    self.set_result, "result", self._render_streamed(streamed, cursor=True)
                )
        return turn

    # ── tool-use demo (self-contained loop, own message list) ────────

    @on(Button.Pressed, "#tool")
    def _on_tool(self) -> None:
        try:
            options = self.query_one(PromptOptionsPanel).options(own_tools=True)
        except ValueError as error:
            self.set_result("result", f"[yellow]{escape(str(error))}[/yellow]")
            return
        if not self._can_start():
            return
        self._busy = True
        self.set_result("result", "[dim]Running the tool-use loop…[/dim]")
        self.run_worker(self._tool_worker(options), exclusive=False, exit_on_error=False)

    async def _tool_worker(self, options: PromptOptions) -> None:
        from ai_api_unified import AIFactory, AITool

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
                messages = [options.user_message(TOOL_DEMO_MESSAGE)]
                kwargs = {"max_response_tokens": MAX_RESPONSE_TOKENS, **options.turn_kwargs()}
                system_prompt = options.system_prompt or TOOL_SYSTEM_PROMPT
                steps: list = []
                for _ in range(MAX_TOOL_ITERATIONS):
                    turn = client.send_conversation(system_prompt, messages, tools=tools, **kwargs)
                    steps.append(("turn", turn))
                    if turn.finish_reason != "tool_use":
                        break
                    client.extend_messages_with_turn(messages, turn)
                    for tool_call in turn.tool_calls:
                        if builtin_tools.asks_approval(tool_call):
                            # The demo answers only its own tool.
                            output = {"approve": False}
                        elif tool_call.builtin_tool is not None:
                            # A tool that runs on the caller's machine: this app runs none.
                            kind = builtin_tools.label(tool_call.builtin_tool)
                            output = {"error": f"This app does not run {kind}."}
                        else:
                            output = _lookup_ticket(str(tool_call.input.get("ticket_id", "")))
                        steps.append(("tool", tool_call, output))
                        messages.append(
                            _tool_result(
                                client,
                                messages,
                                tool_call.id,
                                output,
                                is_error="error" in output,
                            )
                        )
                return steps, builtin_tools.save_files(turn)

            steps, saved = await asyncio.to_thread(run_loop)
            last_turn = steps[-1][1] if steps[-1][0] == "turn" else None
            summary = f"\n\n{results.summary(last_turn, saved)}" if last_turn is not None else ""
            self.set_result(
                "result", self._render_tool_steps(steps) + summary + fallback.route_note(client)
            )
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
        self._pending = None
        self._show_pending()
        self.query_one("#message", Input).value = ""
        self.set_result("result", "[dim]Conversation cleared.[/dim]")
