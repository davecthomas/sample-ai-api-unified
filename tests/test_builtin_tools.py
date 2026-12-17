"""Built-in tools (library 4.15): the entries a call sends, the picker built
from the model's specs, the summary of what ran, the files the tools return,
the allow and deny lists in models.json, and the Completions, Conversation,
and Providers screens. All offline: the factory returns fake clients."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest

pytest.importorskip("ai_api_unified")

import ai_api_unified as aiu  # noqa: E402
from ai_api_unified import (  # noqa: E402
    AIBuiltinToolCall,
    AIBuiltinToolFile,
    AIBuiltinToolOptionSpec,
    AIBuiltinToolSpec,
    AISource,
    AIToolCall,
)
from ai_api_unified.middleware.request_cost import (  # noqa: E402
    AIRequestCostLineItem,
    AIRequestCostReport,
)
from textual.widgets import Collapsible, Input, Static  # noqa: E402

from sample_ai_api_unified import builtin_tools, errors, models_config, paths  # noqa: E402
from sample_ai_api_unified import middleware_profile as mp  # noqa: E402
from sample_ai_api_unified import results  # noqa: E402
from sample_ai_api_unified.prompt_options import PromptOptions  # noqa: E402
from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402
from sample_ai_api_unified.tui.widgets import BuiltinToolsPicker  # noqa: E402

# offline_env comes from tests/conftest.py.


def _option(name, type_="string", required=False):
    return AIBuiltinToolOptionSpec(
        name=name, type=type_, required=required, description=f"The {name} setting."
    )


def _spec(kind, *options, runs_on="provider", own=True):
    return AIBuiltinToolSpec(
        kind=kind,
        runs_on=runs_on,
        provider_type=f"{kind}_v1",
        description=f"Does {kind}.",
        options=list(options),
        with_own_tools=own,
        beta=False,
    )


SPECS = {
    "web_search": _spec(
        "web_search",
        _option("max_uses", "integer"),
        _option("allowed_domains", "string_list"),
        _option("blocked_domains", "string_list"),
    ),
    "mcp": _spec(
        "mcp",
        _option("server_label", required=True),
        _option("server_url", required=True),
        _option("allowed_tools", "string_list"),
    ),
    "maps": _spec("maps", _option("enable_widget", "boolean"), own=False),
    "shell": _spec("shell", runs_on="caller"),
}


def _report(*, fee=Decimal("0.02"), unpriced=()) -> AIRequestCostReport:
    line = AIRequestCostLineItem(
        call_id="c1",
        provider="anthropic",
        provider_engine="claude",
        model="claude-x",
        operation="send_conversation",
        role="attempt",
        served=True,
        outcome="ok",
        builtin_tool_uses={"web_search": 2},
        builtin_tool_usd=fee,
        builtin_tool_unpriced=tuple(unpriced),
    )
    return AIRequestCostReport(
        request_id="req_9",
        operation="send_conversation",
        status="ok",
        started_at_utc=datetime.now(timezone.utc),
        elapsed_ms=5,
        total_usd=Decimal("0.03"),
        unpriced_calls=1 if unpriced else 0,
        calls=[line],
    )


def _turn(text="It is 4.15.", *, finish="complete", tool_calls=(), **fields):
    values = {
        "builtin_tool_uses": {"web_search": 2},
        "cost": _report(),
        **fields,
    }
    return aiu.AITurnResult(
        text=text,
        tool_calls=list(tool_calls),
        finish_reason=aiu.AIFinishReason(finish),
        raw_content={"role": "assistant"},
        usage=aiu.AITokenUsage(input_tokens=30, output_tokens=9),
        provider="anthropic",
        provider_engine="claude",
        model_name="claude-x",
        **values,
    )


class _Caps:
    def __init__(self, specs=None):
        self.builtin_tool_specs = SPECS if specs is None else specs
        self.supports_tool_use = True
        self.supports_async = True
        self.supports_token_counting = True


class _Stream:
    """An ``AIPromptStream``: text pieces, then the tools it ran, which are
    filled after the last piece and before an error it raises."""

    def __init__(self, items):
        self._items = items
        self.builtin_tool_uses: dict = {}
        self.sources: list = []
        self.builtin_tool_calls: list = []

    def __iter__(self):
        for item in self._items:
            if isinstance(item, BaseException):
                self._finish()
                raise item
            yield item
        self._finish()

    def _finish(self):
        self.builtin_tool_uses = {"web_search": 1}
        self.sources = [AISource(url="https://pypi.org/p/x", title=None)]


class _Client:
    PROVIDER_OPTION_RETRY_POLICY = "retry_policy"

    def __init__(self):
        self.capabilities = _Caps()
        self.model_name = "claude-x"
        self.turns: list = []
        self.calls: list[dict] = []
        self.stream: list = []

    def send_prompt_with_result(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return aiu.AIPromptResult(
            text="answer", cost=_report(), builtin_tool_uses={"web_search": 1}
        )

    def send_prompt_streaming(self, prompt, other_params=None):
        self.calls.append({"prompt": prompt, "other_params": other_params})
        return _Stream(self.stream)

    def send_conversation(self, system_prompt, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        return self.turns.pop(0)

    def extend_messages_with_turn(self, messages, turn):
        messages.append({"role": "assistant", "content": turn.text or ""})
        return messages

    def build_tool_result_message(self, *, tool_call_id, result, is_error=False):
        return {"role": "tool", "tool_call_id": tool_call_id, "result": result}


@pytest.fixture
def client(monkeypatch):
    fake = _Client()
    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: fake))
    monkeypatch.setattr(mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile())
    return fake


async def _settle(pilot) -> None:
    await pilot.pause()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


async def _open(pilot, screen_name: str):
    """Show a screen and open its options panel, which checks the model."""
    pilot.app.show_screen(screen_name)
    await pilot.pause()
    screen = pilot.app.query_one(f"{screen_name.title()}Screen")
    screen.query_one(Collapsible).collapsed = False
    await _settle(pilot)
    return screen


def _switch_on(screen, kind: str) -> None:
    next(s for s in screen.query(".builtin-kind") if s.name == kind).value = True


def _set(screen, field_name: str, value: str) -> None:
    next(f for f in screen.query(".builtin-option") if f.name == field_name).value = value


async def _press(pilot, screen, button: str) -> None:
    screen.query_one(button).press()
    await _settle(pilot)


# ── entries ───────────────────────────────────────────────────────────


def test_an_entry_puts_tool_fields_on_the_tool_and_the_rest_in_options():
    tool = builtin_tools.entry(
        "web_search", {"max_uses": 2, "allowed_domains": ["pypi.org"], "search_context_size": "low"}
    )
    assert tool.max_uses == 2 and tool.allowed_domains == ("pypi.org",)
    assert tool.options == {"search_context_size": "low"}


def test_an_entry_the_library_refuses_reads_as_its_own_words():
    with pytest.raises(ValueError, match=r"^Web search: allowed_domains is empty"):
        builtin_tools.entry("web_search", {"allowed_domains": []})


@pytest.mark.parametrize(
    "type_, text, value",
    [
        ("integer", "3", 3),
        ("number", "51.5", 51.5),
        ("string_list", "a.org, b.org c.org", ["a.org", "b.org", "c.org"]),
        ("object", '{"type": "auto"}', {"type": "auto"}),
        ("string", " docs ", "docs"),
        ("string_list", "  ", None),
        ("string_list", ", ,", None),
    ],
)
def test_each_option_type_parses(type_, text, value):
    assert builtin_tools.parse(_option("x", type_), text) == value


@pytest.mark.parametrize("type_", ["integer", "number", "object"])
def test_a_bad_value_names_the_option(type_):
    with pytest.raises(ValueError, match="^X "):
        builtin_tools.parse(_option("x", type_), "[1")


def test_the_app_offers_only_tools_the_provider_runs():
    assert [spec.kind for spec in builtin_tools.offered(SPECS)] == ["web_search", "mcp", "maps"]


def test_prompt_options_carry_the_entries():
    tool = builtin_tools.entry("web_search", {"max_uses": 1})
    options = PromptOptions(builtin_tools=(tool,))
    assert options.params().builtin_tools[0].max_uses == 1
    assert options.turn_kwargs()["builtin_tools"] == [tool]
    assert options.labels() == ["web search"]
    assert "builtin_tools" not in PromptOptions().turn_kwargs()


# ── files ─────────────────────────────────────────────────────────────


def _code_call():
    return AIBuiltinToolCall(
        id="b1",
        kind="code_execution",
        ok=True,
        input={"code": "print(2 + 2)"},
        output="4",
        files=[
            AIBuiltinToolFile(mime_type="image/png", data=b"\x89PNG"),
            AIBuiltinToolFile(mime_type="text/csv", file_id="file_1", container_id="cntr_1"),
        ],
    )


def test_files_with_bytes_are_saved_and_the_rest_stay_with_the_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TOOL_FILES_DIR", tmp_path)
    saved = builtin_tools.save_files(_turn(builtin_tool_calls=[_code_call()]))
    assert list(saved) == [(0, 0)]
    assert saved[(0, 0)].suffix == ".png" and saved[(0, 0)].read_bytes() == b"\x89PNG"


# ── results.summary ───────────────────────────────────────────────────


def test_summary_names_the_fee_in_the_cost_and_the_unpriced_kinds():
    turn = _turn(cost=_report(fee=Decimal("0.02"), unpriced=("code_execution",)))
    text = results.summary(turn)
    assert "web search ×2, tool fee $0.020000 in the cost" in text
    assert "no price on record for code execution, so the cost leaves it out" in text
    assert "(1 unpriced)" in text


def test_summary_lists_each_tool_call_its_files_and_the_sources(tmp_path):
    turn = _turn(
        builtin_tool_calls=[_code_call()],
        sources=[AISource(url="https://pypi.org/p/x", title="x on PyPI")],
        container_id="cntr_1",
    )
    text = results.summary(turn, {(0, 0): tmp_path / "plot.png"})
    assert "Tool calls:\n  1. code execution\n     print(2 + 2)\n     output:\n       4" in text
    assert f"file saved to {tmp_path / 'plot.png'}" in text
    assert "file file_1 in container cntr_1, kept by the provider" in text
    assert "code ran in container cntr_1" in text
    assert "Sources:\n  1. x on PyPI\n     https://pypi.org/p/x" in text


@pytest.mark.parametrize("usd_saved", [Decimal("0.0012"), None])
def test_a_cached_answer_keeps_its_saved_files(tmp_path, usd_saved):
    turn = _turn(builtin_tool_calls=[_code_call()], cache_hit=True, usd_saved=usd_saved)
    text = results.summary(turn, {(0, 0): tmp_path / "plot.png"})
    assert "response cache hit" in text
    assert f"file saved to {tmp_path / 'plot.png'}" in text


def test_summary_says_what_to_do_about_an_empty_answer():
    assert "raise max tokens" in results.summary(_turn(""))


def test_summary_of_a_call_without_tools_has_no_tool_lines():
    text = results.summary(_turn(builtin_tool_uses={}))
    assert "web search" not in text and "Tool calls" not in text


# ── errors ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "error, headline",
    [
        (
            aiu.AiBuiltinToolDeniedError("denied", engine="claude", kind="mcp", reason="deny"),
            "models.json does not allow this built-in tool",
        ),
        (aiu.AiProviderRefusalError("declined"), "The provider declined the request"),
        (aiu.AiProviderTurnPausedError("paused"), "The model was still running its tools"),
        (
            aiu.AiGuardrailBlockedError(
                "blocked",
                check="prompt_injection",
                direction="input",
                backend="regex",
                source="tool_result",
            ),
            "Guardrails blocked a tool result",
        ),
    ],
)
def test_the_new_library_errors_are_warnings_with_their_own_headline(error, headline):
    described = errors.describe(error)
    assert described.severity == errors.WARNING and described.headline == headline
    assert not described.unexpected


def test_a_denied_advisor_model_shows_the_library_message():
    message = "advisor model claude-opus-4-8 is denied by models.json"
    error = aiu.AiModelDeniedError(message, engine="claude", model="claude-opus-4-8", reason="deny")
    described = errors.describe(error)
    assert described.headline == "The configured allow or deny list refuses this model"
    assert described.message == message and not described.unexpected


# ── models.json ───────────────────────────────────────────────────────


def test_the_lists_are_written_into_models_json_and_put_back(tmp_path, monkeypatch):
    file = tmp_path / "models.json"
    file.write_text(json.dumps({"completions": {"engine": "claude"}}))
    monkeypatch.setenv("AI_MODELS_CONFIG", str(file))
    before = models_config.signature()
    previous = models_config.set_builtin_lists(("web_search",), ("claude:mcp",))
    assert json.loads(file.read_text())["completions"] == {
        "engine": "claude",
        "builtin_tools": {"allow": ["web_search"], "deny": ["claude:mcp"]},
    }
    assert models_config.builtin_lists() == (("web_search",), ("claude:mcp",))
    assert models_config.signature() != before
    models_config.restore(previous)
    assert json.loads(file.read_text()) == {"completions": {"engine": "claude"}}


def test_no_lists_leave_no_file_behind(tmp_path, monkeypatch):
    file = tmp_path / "models.json"
    monkeypatch.setenv("AI_MODELS_CONFIG", str(file))
    assert models_config.set_builtin_lists((), ()) is None
    assert not file.exists()
    models_config.set_builtin_lists((), ("mcp",))
    previous = models_config.set_builtin_lists((), ())
    assert not file.exists()
    models_config.restore(previous)
    assert models_config.builtin_lists() == ((), ("mcp",))


@pytest.mark.parametrize(
    "value, reason",
    [("", "is blank"), ('{"completions": {}}', "holds the models document"), ("m.yaml", "YAML")],
)
def test_the_lists_cannot_be_edited_where_there_is_no_json_file(monkeypatch, value, reason):
    monkeypatch.setenv("AI_MODELS_CONFIG", value)
    assert reason in models_config.not_editable()


# ── the picker ────────────────────────────────────────────────────────


async def test_the_picker_shows_the_tools_the_provider_runs(offline_env, client):
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        assert [s.name for s in screen.query(".builtin-kind")] == ["web_search", "mcp", "maps"]
        descriptions = [str(d.renderable) for d in screen.query(".builtin-description")]
        assert descriptions[0] == "Does web_search."
        settings = screen.query_one("#builtin-settings-mcp")
        assert not settings.display
        _switch_on(screen, "mcp")
        await pilot.pause()
        assert settings.display


async def test_the_picker_says_when_a_model_has_none(offline_env, client):
    client.capabilities = _Caps({"shell": SPECS["shell"]})
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        assert not screen.query(".builtin-kind")
        status = str(screen.query_one("#builtin-status", Static).renderable)
        assert "none on this model" in status


async def test_a_required_setting_stops_the_call(offline_env, client):
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        _switch_on(screen, "mcp")
        _set(screen, "mcp:server_label", "docs")
        with pytest.raises(ValueError, match="^Mcp needs server url."):
            screen.query_one(BuiltinToolsPicker).selection()


async def test_a_tool_that_cannot_share_a_turn_is_refused_for_own_tools(offline_env, client):
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        _switch_on(screen, "maps")
        picker = screen.query_one(BuiltinToolsPicker)
        assert len(picker.selection()["builtin_tools"]) == 1
        with pytest.raises(ValueError, match="maps cannot share a turn"):
            picker.selection(own_tools=True)


async def test_a_model_change_asks_for_the_tools_again(offline_env, client, monkeypatch):
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        _switch_on(screen, "web_search")
        monkeypatch.setenv("COMPLETIONS_MODEL_NAME", "another-model")
        with pytest.raises(ValueError, match="model or its tool lists changed"):
            screen.query_one(BuiltinToolsPicker).selection()


# ── Completions ───────────────────────────────────────────────────────


async def test_completions_sends_the_tools_and_their_settings(offline_env, client):
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        screen.query_one("#prompt", Input).value = "What is the newest release?"
        _switch_on(screen, "web_search")
        _set(screen, "web_search:max_uses", "2")
        _switch_on(screen, "mcp")
        _set(screen, "mcp:server_label", "docs")
        _set(screen, "mcp:server_url", "https://mcp.example.com")
        await _press(pilot, screen, "#send")
        search, mcp = client.calls[0]["other_params"].builtin_tools
        assert search.kind == "web_search" and search.max_uses == 2
        assert mcp.options == {"server_label": "docs", "server_url": "https://mcp.example.com"}
        assert "web search ×1" in screen._last_result


async def test_a_stream_shows_its_tools_after_the_last_piece(offline_env, client):
    client.stream = ["The newest ", "is 4.15."]
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        screen.query_one("#prompt", Input).value = "What is the newest release?"
        await _press(pilot, screen, "#stream")
        assert "The newest is 4.15." in screen._last_result
        assert "web search ×1" in screen._last_result
        assert "Sources:\n  1. https://pypi.org/p/x" in screen._last_result


async def test_a_streamed_answer_and_its_sources_stay_when_an_error_follows(offline_env, client):
    client.stream = ["Part of ", "an answer", aiu.AiProviderTurnPausedError("still paused")]
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "completions")
        screen.query_one("#prompt", Input).value = "Research this."
        await _press(pilot, screen, "#stream")
        assert "Part of an answer" in screen._last_result
        assert "https://pypi.org/p/x" in screen._last_result
        assert "The model was still running its tools" in screen._last_result


# ── Conversation ──────────────────────────────────────────────────────


async def test_a_conversation_turn_offers_the_chosen_tools(offline_env, client):
    client.turns = [_turn()]
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "conversation")
        screen.query_one("#message", Input).value = "What changed in 4.15?"
        _switch_on(screen, "web_search")
        await _press(pilot, screen, "#send")
        (tool,) = client.calls[0]["builtin_tools"]
        assert tool.kind == "web_search"
        assert "web search ×2" in screen._last_result
        assert not screen.query_one("#pending-actions").display


async def test_continue_offers_the_paused_turns_tools_again(offline_env, client):
    client.turns = [_turn("Searching…", finish="paused"), _turn("Done.")]
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "conversation")
        screen.query_one("#message", Input).value = "Research this."
        _switch_on(screen, "web_search")
        await _press(pilot, screen, "#send")
        assert "Press Continue" in screen._last_result
        assert screen.query_one("#continue").display
        assert not screen.query_one("#approve").display
        # The tools offered again are the paused turn's, not the panel's.
        next(s for s in screen.query(".builtin-kind") if s.name == "web_search").value = False
        await _press(pilot, screen, "#continue")
        first, second = client.calls
        assert second["builtin_tools"] == first["builtin_tools"]
        assert len(second["messages"]) == len(first["messages"]) + 1
        assert "Done." in screen._last_result and "Press Continue" not in screen._last_result
        assert not screen.query_one("#pending-actions").display


@pytest.mark.parametrize("button, approve", [("#approve", True), ("#deny", False)])
async def test_an_mcp_approval_request_waits_for_the_user(offline_env, client, button, approve):
    ask = AIToolCall(
        id="ask_1",
        name="mcp_approval_request",
        input={"server_label": "docs", "name": "search"},
        builtin_tool="mcp",
    )
    client.turns = [_turn("", finish="tool_use", tool_calls=[ask]), _turn("Found it.")]
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "conversation")
        screen.query_one("#message", Input).value = "Search the docs."
        await _press(pilot, screen, "#send")
        assert "asks to call a tool on an MCP server" in screen._last_result
        assert screen.query_one("#approve").display and not screen.query_one("#continue").display
        await _press(pilot, screen, button)
        answer = client.calls[1]["messages"][-1]
        assert answer == {"role": "tool", "tool_call_id": "ask_1", "result": {"approve": approve}}
        verdict = "Approved" if approve else "Denied"
        assert f"{verdict} the MCP tool call." in screen._last_result


async def test_a_caller_run_tool_call_is_not_an_approval_request(offline_env, client):
    shell = AIToolCall(id="sh_1", name="bash", input={"command": "ls"}, builtin_tool="shell")
    assert not builtin_tools.asks_approval(shell)
    client.turns = [_turn("", finish="tool_use", tool_calls=[shell])]
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "conversation")
        screen.query_one("#message", Input).value = "List the files."
        await _press(pilot, screen, "#send")
        assert not screen.query_one("#pending-actions").display
        assert "MCP server" not in screen._last_result
        client.turns = [_turn("", finish="tool_use", tool_calls=[shell]), _turn("Done.")]
        client.calls.clear()
        await _press(pilot, screen, "#tool")
        answer = client.calls[1]["messages"][-1]
        assert answer["result"] == {"error": "This app does not run shell."}


async def test_the_tool_use_demo_refuses_a_tool_that_cannot_share_a_turn(offline_env, client):
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        screen = await _open(pilot, "conversation")
        _switch_on(screen, "maps")
        await _press(pilot, screen, "#tool")
        assert "maps cannot share a turn" in screen._last_result
        assert client.calls == []


# ── Providers ─────────────────────────────────────────────────────────


async def test_saving_the_lists_shows_what_the_model_offers_now(
    offline_env, client, tmp_path, monkeypatch
):
    file = tmp_path / "models.json"
    monkeypatch.setenv("AI_MODELS_CONFIG", str(file))
    client.capabilities = _Caps({"web_search": SPECS["web_search"]})
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        pilot.app.show_screen("providers")
        await pilot.pause()
        screen = pilot.app.query_one("ProvidersScreen")
        screen.query_one("#builtin-deny", Input).value = "mcp, maps"
        await _press(pilot, screen, "#builtin-save")
        assert json.loads(file.read_text()) == {
            "completions": {"builtin_tools": {"deny": ["mcp", "maps"]}}
        }
        status = str(screen.query_one("#builtin-lists-status", Static).renderable)
        assert "offers: web search." in status


async def test_lists_the_library_refuses_are_put_back(offline_env, client, tmp_path, monkeypatch):
    file = tmp_path / "models.json"
    file.write_text('{"completions": {"engine": "claude"}}')
    monkeypatch.setenv("AI_MODELS_CONFIG", str(file))

    def refuse():
        raise ValueError("Models config is invalid: completions.builtin_tools.deny: 'nope'")

    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(refuse))
    async with SampleApp().run_test(size=(140, 80)) as pilot:
        pilot.app.show_screen("providers")
        await pilot.pause()
        screen = pilot.app.query_one("ProvidersScreen")
        screen.query_one("#builtin-deny", Input).value = "nope:x"
        await _press(pilot, screen, "#builtin-save")
        assert file.read_text() == '{"completions": {"engine": "claude"}}'
        status = str(screen.query_one("#builtin-lists-status", Static).renderable)
        assert "Not saved" in status
