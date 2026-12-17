"""A scripted ADK model for the ADK agent tests.

``WeatherLlm`` stands in for ``UnifiedLlm``. A question about the weather in
a city gets a ``get_weather`` call; any other message gets an answer read
from the last tool result in the request, which ADK builds from the stored
session. So a follow-up on a new instance can answer only when the history
came back from the store.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator

from google.adk.models import BaseLlm, LlmResponse
from google.genai import types

METADATA = {
    "ai_api_unified": {
        "provider_engine": "claude",
        "model_name": "claude-haiku-4-5",
        "provider": "anthropic",
        "cost_usd": "0.001000",
    }
}


def usage(prompt: int = 100, answer: int = 20) -> types.GenerateContentResponseUsageMetadata:
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt, candidates_token_count=answer
    )


def model_reply(*parts: types.Part, **fields: Any) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=list(parts)), **fields)


class WeatherLlm(BaseLlm):
    model: str = "scripted"
    #: Every request the agent sent, in order.
    requests: list[Any] = []

    async def generate_content_async(
        self, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request)
        last = llm_request.contents[-1].parts[0]
        if last.text and "weather in" in last.text.lower():
            city = last.text.rsplit(" ", 1)[-1].strip("?")
            call = types.FunctionCall(id="call-1", name="get_weather", args={"city": city})
            yield model_reply(
                types.Part(function_call=call), custom_metadata=METADATA, usage_metadata=usage()
            )
            return
        result = tool_results(llm_request)[-1]
        text = f"You asked about {result['city']}; it was {result['temp_c']}°C."
        if stream:
            for word in text.split(" "):
                yield model_reply(types.Part(text=word + " "), partial=True)
        yield model_reply(
            types.Part(text=text), custom_metadata=METADATA, usage_metadata=usage(120, 12)
        )


def tool_results(llm_request: Any) -> list[dict[str, Any]]:
    """The tool results in a request's history, oldest first."""
    return [
        part.function_response.response
        for content in llm_request.contents
        for part in content.parts or []
        if part.function_response is not None
    ]
