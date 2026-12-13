"""The Structured responses screen: templates, the editable prompt and schema,
native and prompt-engineered structured output, and their errors. All
offline: the factory returns a fake client."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("ai_api_unified")

import ai_api_unified as aiu  # noqa: E402
from textual.widgets import Input, Select, Switch, TextArea  # noqa: E402

from sample_ai_api_unified.structured_schemas import (  # noqa: E402
    PERSON,
    TEMPLATES,
    prompt_class,
)
from sample_ai_api_unified.tui.app import SampleApp  # noqa: E402

# offline_env comes from tests/conftest.py.


def _result(data, finish="complete"):
    return aiu.AIStructuredOutputResult(
        data=data,
        finish_reason=aiu.AIFinishReason(finish),
        usage=aiu.AITokenUsage(input_tokens=20, output_tokens=8),
        raw_text=json.dumps(data) if data is not None else "",
        provider_engine="google-gemini",
        model_name="gemini-x",
    )


class _Caps:
    def __init__(self, structured=True, async_=True):
        self.supports_structured_output = structured
        self.supports_async = async_


class _Client:
    def __init__(self, *, result=None, caps=None, error=None):
        self._result = result or _result({"name": "Ada Byron", "city": "Lisbon"})
        self.capabilities = caps or _Caps()
        self.model_name = "fake-model"
        self._error = error
        self.calls: list[dict] = []

    def _answer(self, method, kwargs):
        self.calls.append({"method": method, **kwargs})
        if self._error is not None:
            raise self._error
        return self._result

    def send_structured_output(self, **kwargs):
        return self._answer("send_structured_output", kwargs)

    async def asend_structured_output(self, **kwargs):
        return self._answer("asend_structured_output", kwargs)

    def strict_schema_prompt(self, *, prompt, response_model, max_response_tokens, other_params):
        self.calls.append(
            {
                "method": "strict_schema_prompt",
                "prompt": prompt,
                "response_model": response_model,
                "max_response_tokens": max_response_tokens,
                "other_params": other_params,
            }
        )
        if max_response_tokens < 2048:
            raise aiu.StructuredResponseTokenLimitError(
                message="max_response_tokens 64 is below 2048",
                provider_name="google-gemini",
                model_name="gemini-x",
                max_response_tokens=max_response_tokens,
                minimum_supported_tokens=2048,
            )
        return response_model.model_validate({"name": "Ada Byron", "city": "Lisbon"})


@pytest.fixture
def client(monkeypatch):
    fake = _Client()
    monkeypatch.setattr(aiu.AIFactory, "get_ai_completions_client", staticmethod(lambda: fake))
    return fake


async def _screen(pilot):
    pilot.app.show_screen("structured")
    await pilot.pause()
    return pilot.app.query_one("StructuredScreen")


async def _press(pilot, button: str) -> None:
    pilot.app.query_one("StructuredScreen").query_one(button).press()
    await pilot.pause()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


# ── templates ─────────────────────────────────────────────────────────


async def test_the_person_template_is_loaded_at_start(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        assert screen.query_one("#prompt", TextArea).text == PERSON.prompt()
        assert json.loads(screen.query_one("#schema", TextArea).text) == PERSON.schema


async def test_generated_text_fills_the_person_template(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        screen._load(PERSON, "Lena Fogg teaches violin in Bergen.")
        assert screen.query_one("#prompt", TextArea).text.endswith("teaches violin in Bergen.")


def test_every_template_schema_is_an_object_listing_what_it_requires():
    for template in TEMPLATES:
        assert template.schema["type"] == "object"
        assert template.schema["required"] == list(template.schema["properties"])


def test_prompt_class_keeps_every_value_the_schema_names():
    template = TEMPLATES[2]
    cls = prompt_class(template.prompt(), template.schema)
    answer = cls.model_validate({"name": "P", "address": {"city": "Oakland"}})
    assert cls.get_prompt() == template.prompt()
    assert cls.model_json_schema() == template.schema
    assert answer.model_dump(exclude={"prompt"})["address"] == {"city": "Oakland"}


# ── send_structured_output ────────────────────────────────────────────


async def test_send_passes_the_schema_and_shows_the_data(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        call = client.calls[0]
        assert call["method"] == "send_structured_output"
        assert call["prompt"] == PERSON.prompt()
        assert call["response_schema"] == PERSON.schema
        out = screen._last_result
        assert "finish_reason complete" in out and "Ada Byron" in out
        assert "20 in / 8 out tokens" in out


async def test_options_reach_the_structured_call(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        screen.query_one("#opt-system", Input).value = "Be exact."
        screen.query_one("#opt-temperature", Input).value = "0"
        screen.query_one("#opt-thinking", Select).value = "high"
        screen.query_one("#opt-pin", Input).value = "claude:claude-haiku-5-5"
        screen.query_one("#opt-no-fallback", Switch).value = True
        await _press(pilot, "#send")
        call = client.calls[0]
        assert call["system_prompt"] == "Be exact."
        assert call["temperature"] == 0
        assert call["provider_options"] == {
            "thinking_level": "high",
            "model": "claude:claude-haiku-5-5",
            "fallback": "none",
        }
        assert "max_response_tokens" not in call


async def test_attached_images_go_in_a_user_message(offline_env, client, tmp_path):
    picture = tmp_path / "receipt.png"
    picture.write_bytes(b"\x89PNG fake")
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        screen.query_one("PromptOptionsPanel").attach(picture)
        await _press(pilot, "#send")
        call = client.calls[0]
        assert "prompt" not in call
        (message,) = call["messages"]
        assert message["content"][0] == {"type": "text", "text": PERSON.prompt()}
        assert message["content"][1]["mime_type"] == "image/png"


async def test_a_schema_that_is_not_json_is_reported(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        screen.query_one("#schema", TextArea).load_text("{not json")
        await _press(pilot, "#send")
        assert "The schema is not valid JSON" in screen._last_result
        assert client.calls == []


async def test_a_truncated_answer_says_to_raise_max_tokens(offline_env, client):
    client._result = _result(None, finish="length")
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        assert "ran out of tokens" in screen._last_result


async def test_a_validation_error_shows_the_raw_answer(offline_env, client):
    client._error = aiu.StructuredOutputValidationError(
        "missing required field city",
        raw_text='{"name": "Ada"}',
        finish_reason="complete",
        usage=aiu.AITokenUsage(input_tokens=5, output_tokens=7),
    )
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        out = screen._last_result
        assert "did not match the schema: missing required field city" in out
        assert '{"name": "Ada"}' in out and "7 out tokens" in out


async def test_send_needs_native_structured_output(offline_env, client):
    client.capabilities.supports_structured_output = False
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        assert "supports_structured_output is False" in screen._last_result
        assert client.calls == []


async def test_missing_credentials_are_named(offline_env, client, monkeypatch):
    monkeypatch.setenv("COMPLETIONS_ENGINE", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        assert "no OpenAI credentials (OPENAI_API_KEY)" in screen._last_result


async def test_a_provider_error_names_its_status(offline_env, client):
    client._error = aiu.AiProviderRequestError("rate limited", status_code=429)
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        out = screen._last_result
        assert "HTTP 429, rate_limited" in out and "This can pass; try again." in out


async def test_a_capability_error_reads_as_a_note(offline_env, client):
    client._error = aiu.AiProviderCapabilityUnsupportedError("not implemented here")
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#send")
        out = screen._last_result
        assert "This engine does not do that" in out and "Unexpected" not in out


# ── asend_structured_output ───────────────────────────────────────────


async def test_async_send_awaits_the_twin(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#async")
        assert client.calls[0]["method"] == "asend_structured_output"
        assert "asend_structured_output → finish_reason complete" in screen._last_result


async def test_async_send_needs_an_async_client(offline_env, client):
    client.capabilities.supports_async = False
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#async")
        assert "supports_async is False" in screen._last_result
        assert client.calls == []


# ── strict_schema_prompt ──────────────────────────────────────────────


async def test_strict_schema_prompt_parses_into_the_edited_schema(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#strict")
        call = client.calls[0]
        assert call["max_response_tokens"] == 2048
        assert call["response_model"].model_json_schema() == PERSON.schema
        assert "parsed into EditedSchema" in screen._last_result
        assert "Ada Byron" in screen._last_result


async def test_the_token_limit_guard_shows_the_refusal(offline_env, client):
    async with SampleApp().run_test(size=(120, 50)) as pilot:
        screen = await _screen(pilot)
        await _press(pilot, "#limit")
        assert client.calls[0]["max_response_tokens"] == 64
        assert "refused a 64-token budget" in screen._last_result


def test_summary_names_a_temperature_the_model_did_not_take():
    from ai_api_unified.ai_base import AITemperatureResolution

    from sample_ai_api_unified import results

    result = _result({"name": "Ada"}).model_copy(
        update={
            "temperature": AITemperatureResolution(
                requested=0.5, applied=None, reason="thinking_on"
            )
        }
    )
    assert "temperature 0.5 applied as none (thinking_on)" in results.summary(result)
