"""Built-in tools (library 4.15): the options that carry them, the picker
that offers a model's tools, the summary of what ran, and the Completions and
Conversation screens. All offline: the factory returns fake clients."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

pytest.importorskip("ai_api_unified")

import ai_api_unified as aiu  # noqa: E402
from ai_api_unified import AIBuiltinToolKind, AIBuiltinToolOption, AISource  # noqa: E402
from ai_api_unified.middleware.request_cost import (  # noqa: E402
    AIRequestCostLineItem,
    AIRequestCostReport,
)
from textual.widgets import Collapsible, Input, Switch  # noqa: E402

from sample_ai_api_unified import middleware_profile as mp  # noqa: E402
from sample_ai_api_unified import results  # noqa: E402
from sample_ai_api_unified.prompt_options import PromptOptions, parse_domains  # noqa: E402
from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402
from sample_ai_api_unified.tui.widgets import BuiltinToolsPicker  # noqa: E402

# offline_env comes from tests/conftest.py.

ALL_OPTIONS = (
    AIBuiltinToolOption.MAX_USES,
    AIBuiltinToolOption.DOMAIN_FILTERS,
    AIBuiltinToolOption.WITH_OWN_TOOLS,
)


def _report(*, fee: Decimal | None = Decimal("0.02"), uses=None, unpriced=0) -> AIRequestCostReport:
    line = AIRequestCostLineItem(
        call_id="c1",
        provider="anthropic",
        provider_engine="claude",
        model="claude-x",
        operation="send_conversation",
        role="attempt",
        served=True,
        outcome="ok",
        builtin_tool_uses=uses if uses is not None else {"web_search": 2},
        builtin_tool_usd=fee,
    )
    return AIRequestCostReport(
        request_id="req_9",
        operation="send_conversation",
        status="ok",
        started_at_utc=datetime.now(timezone.utc),
        elapsed_ms=5,
        total_usd=Decimal("0.03"),
        unpriced_calls=unpriced,
        calls=[line],
    )


def _turn(text="It is 4.15.", *, finish="complete", uses=None, fee=Decimal("0.02"), sources=()):
    return aiu.AITurnResult(
        text=text,
        tool_calls=[],
        finish_reason=aiu.AIFinishReason(finish),
        raw_content={"role": "assistant"},
        usage=aiu.AITokenUsage(input_tokens=30, output_tokens=9),
        provider="anthropic",
        provider_engine="claude",
        model_name="claude-x",
        builtin_tool_uses=uses if uses is not None else {"web_search": 2},
        sources=list(sources),
        cost=_report(fee=fee, uses=uses, unpriced=0 if fee is not None else 1),
    )


class _Caps:
    def __init__(self, kinds=(AIBuiltinToolKind.WEB_SEARCH,), options=ALL_OPTIONS):
        self.builtin_tools = tuple(kinds)
        self.builtin_tool_options = tuple(options)
        self.supports_tool_use = True
        self.supports_async = True
        self.supports_token_counting = True


class _Client:
    PROVIDER_OPTION_RETRY_POLICY = "retry_policy"

    def __init__(self, caps=None, turns=()):
        self.capabilities = caps or _Caps()
        self.model_name = "claude-x"
        self._turns = list(turns)
        self.calls: list[dict] = []

    def send_prompt_with_result(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return aiu.AIPromptResult(
            text="answer", cost=_report(), builtin_tool_uses={"web_search": 1}
        )

    def send_conversation(self, system_prompt, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        return self._turns.pop(0)

    def extend_messages_with_turn(self, messages, turn):
        messages.append({"role": "assistant", "content": turn.text or ""})
        return messages


@pytest.fixture
def client(monkeypatch):
    fake = _Client()
    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: fake))
    monkeypatch.setattr(mp, "read_profile", lambda *a, **k: mp.MiddlewareProfile())
    return fake


async def _open_options(pilot, screen_name: str):
    """Show a screen and open its options panel, which checks the model."""
    pilot.app.show_screen(screen_name)
    await pilot.pause()
    screen = pilot.app.screen.query_one(f"{screen_name.title()}Screen")
    screen.query_one(Collapsible).collapsed = False
    await pilot.pause()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    return screen


async def _press(pilot, screen, button: str) -> None:
    screen.query_one(button).press()
    await pilot.pause()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


# ── PromptOptions ─────────────────────────────────────────────────────


def test_entries_carry_the_limits_for_every_kind():
    options = PromptOptions(
        builtin_tools=("web_search", "web_fetch"),
        builtin_max_uses=3,
        allowed_domains=("pypi.org",),
    )
    expected = {"max_uses": 3, "allowed_domains": ["pypi.org"]}
    assert options.builtin_tool_entries() == [
        {"kind": "web_search", **expected},
        {"kind": "web_fetch", **expected},
    ]
    assert [tool.kind.value for tool in options.params().builtin_tools] == [
        "web_search",
        "web_fetch",
    ]
    assert options.turn_kwargs()["builtin_tools"] == options.builtin_tool_entries()
    assert options.labels() == ["web search", "web fetch"]


def test_no_builtin_tools_sends_none():
    options = PromptOptions()
    assert options.params().builtin_tools is None
    assert "builtin_tools" not in options.turn_kwargs()


def test_domains_split_on_commas_and_spaces():
    assert parse_domains(" pypi.org, docs.python.org  example.com,") == (
        "pypi.org",
        "docs.python.org",
        "example.com",
    )


# ── results.summary ───────────────────────────────────────────────────


def test_summary_counts_uses_and_names_the_fee_and_sources():
    turn = _turn(sources=[AISource(url="https://pypi.org/p/x", title="x on PyPI")])
    text = results.summary(turn)
    assert "web search ×2, fee $0.020000" in text
    assert "Sources:\n  1. x on PyPI\n     https://pypi.org/p/x" in text


def test_summary_says_when_a_fee_is_not_published():
    text = results.summary(_turn(fee=None))
    assert "web search ×2, fee not published" in text
    assert "$0.030000 (1 unpriced)" in text


def test_summary_of_a_call_without_builtin_tools_has_no_tool_line():
    text = results.summary(_turn(uses={}))
    assert "web search" not in text and "Sources" not in text


# ── the picker ────────────────────────────────────────────────────────


async def test_the_picker_offers_the_models_tools_and_limits(offline_env, client):
    client.capabilities = _Caps(
        kinds=(AIBuiltinToolKind.WEB_SEARCH, AIBuiltinToolKind.WEB_FETCH),
        options=(AIBuiltinToolOption.MAX_USES,),
    )
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "completions")
        picker = screen.query_one(BuiltinToolsPicker)
        assert [switch.name for switch in picker.query(".builtin-kind")] == [
            "web_search",
            "web_fetch",
        ]
        assert picker.query_one("#builtin-max-uses").display
        assert not picker.query_one("#builtin-allowed").display


async def test_the_picker_says_when_a_model_has_none(offline_env, client):
    client.capabilities = _Caps(kinds=(), options=())
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "completions")
        picker = screen.query_one(BuiltinToolsPicker)
        assert not picker.query(".builtin-kind")
        assert "none on this model" in str(picker.query_one("#builtin-status").renderable)


async def test_the_picker_refuses_both_domain_filters(offline_env, client):
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "completions")
        screen.query_one(".builtin-kind", Switch).value = True
        screen.query_one("#builtin-allowed", Input).value = "pypi.org"
        screen.query_one("#builtin-blocked", Input).value = "example.com"
        with pytest.raises(ValueError, match="not both"):
            screen.query_one(BuiltinToolsPicker).selection()


async def test_a_model_change_clears_the_picker(offline_env, client, monkeypatch):
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "completions")
        screen.query_one(".builtin-kind", Switch).value = True
        monkeypatch.setenv("COMPLETIONS_MODEL_NAME", "another-model")
        with pytest.raises(ValueError, match="model changed"):
            screen.query_one(BuiltinToolsPicker).selection()


# ── Completions ───────────────────────────────────────────────────────


async def test_completions_sends_the_chosen_tool_in_other_params(offline_env, client):
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "completions")
        screen.query_one("#prompt", Input).value = "What is the newest release?"
        screen.query_one(".builtin-kind", Switch).value = True
        screen.query_one("#builtin-max-uses", Input).value = "2"
        await _press(pilot, screen, "#send")
        (tool,) = client.calls[0]["other_params"].builtin_tools
        assert tool.kind.value == "web_search" and tool.max_uses == 2
        assert "web search ×1" in screen._last_result


# ── Conversation ──────────────────────────────────────────────────────


async def test_a_conversation_turn_passes_builtin_tools(offline_env, client):
    client._turns = [_turn()]
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "conversation")
        screen.query_one("#message", Input).value = "What changed in 4.15?"
        screen.query_one(".builtin-kind", Switch).value = True
        await _press(pilot, screen, "#send")
        assert client.calls[0]["builtin_tools"] == [{"kind": "web_search"}]
        assert "web search ×2" in screen._last_result


async def test_continue_resumes_a_paused_turn_without_a_new_message(offline_env, client):
    client._turns = [_turn("Searching…", finish="paused"), _turn("Done.")]
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "conversation")
        screen.query_one("#message", Input).value = "Research this."
        await _press(pilot, screen, "#send")
        assert "Press Continue" in screen._last_result
        await _press(pilot, screen, "#continue")
        first, second = client.calls
        assert len(second["messages"]) == len(first["messages"]) + 1
        assert second["messages"][-1]["role"] == "assistant"
        assert "Done." in screen._last_result and "Press Continue" not in screen._last_result


async def test_continue_needs_a_paused_turn(offline_env, client):
    async with SampleApp().run_test(size=(140, 60)) as pilot:
        screen = await _open_options(pilot, "conversation")
        await _press(pilot, screen, "#continue")
        assert "Nothing to continue" in screen._last_result
        assert client.calls == []
