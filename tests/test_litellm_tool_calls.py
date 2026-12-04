"""Regression tests: LiteLLM tool-calling completions must not require MCP 2.x.

LiteLLM 1.108.3 imported its proxy MCP gateway on every ``completion()`` call
that passed ``tools``. That module needs ``mcp.types.CacheableResult`` (mcp>=2.3),
while this project locks mcp 1.x for smolagents/mcpadapt, so every agent run
failed with ``ImportError`` before reaching the provider. LiteLLM 1.108.25 only
imports the gateway when the tools reference it.

``mock_response`` keeps these tests offline: no network call and no API key.
"""

from typing import Any

import litellm
from smolagents import LiteLLMModel, Tool

MODEL_ID = "openrouter/deepseek/deepseek-v4.1-flash-1017"

FUNCTION_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "noop",
        "description": "Does nothing.",
        "parameters": {"type": "object", "properties": {}},
    },
}


class _NoopTool(Tool):
    name = "noop"
    description = "Does nothing."
    inputs: dict[str, Any] = {}  # noqa: RUF012
    output_type = "string"

    def forward(self) -> str:
        return "ok"


def test_litellm_completion_with_function_tools_does_not_import_mcp_gateway():
    response = litellm.completion(
        model=MODEL_ID,
        messages=[{"role": "user", "content": "hi"}],
        tools=[FUNCTION_TOOL],
        mock_response="ok",
    )

    assert response.choices[0].message.content == "ok"


def test_smolagents_litellm_model_generates_with_tools():
    model = LiteLLMModel(model_id=MODEL_ID, api_key="test-key-not-used", mock_response="ok")

    message = model.generate(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        tools_to_call_from=[_NoopTool()],
    )

    assert message.content == "ok"
