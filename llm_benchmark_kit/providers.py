"""Provider adapters: OpenAI-compatible path and Anthropic native path."""

from __future__ import annotations

from typing import Any

from anthropic import Anthropic
from openai import OpenAI

from llm_benchmark_kit.tools import json_schema_for, REGISTRY


class ProviderError(Exception):
    """Raised when a provider call fails in an unrecoverable way."""


def _openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": spec.description,
                "parameters": json_schema_for(name),
            },
        }
        for name, spec in REGISTRY.items()
    ]


def _anthropic_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "description": spec.description,
            "input_schema": json_schema_for(name),
        }
        for name, spec in REGISTRY.items()
    ]


class OpenAIProvider:
    """Works for OpenAI, Azure, Ollama, and any OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        azure: bool = False,
        azure_endpoint: str | None = None,
        azure_api_version: str | None = None,
    ) -> None:
        self.model = model
        self._azure = azure
        if azure:
            if not azure_endpoint or not azure_api_version:
                raise ProviderError("azure requires azure_endpoint and azure_api_version")
            self._client = OpenAI(
                api_key=api_key,
                base_url=f"{azure_endpoint.rstrip('/')}/openai/deployments/{model}",
                default_query={"api-version": azure_api_version},
                default_headers={"api-key": api_key or ""},
            )
        else:
            self._client = OpenAI(api_key=api_key, base_url=base_url)

    def start(self, prompt: str) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        return {"messages": messages, "prompt_tokens": 0, "completion_tokens": 0}

    def step(self, state: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": state["messages"],
            "tools": _openai_tools(),
        }
        if self._azure:
            kwargs.pop("model", None)

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        tool_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
            for tc in msg.tool_calls:
                tool_calls.append(
                    {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                )

        usage = response.usage
        return {
            "assistant_message": assistant_msg,
            "tool_calls": tool_calls,
            "final_text": None if tool_calls else (msg.content or ""),
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        }

    def append_tool_results(
        self,
        state: dict[str, Any],
        step: dict[str, Any],
        tool_results: list[dict[str, Any]],
    ) -> None:
        assistant_msg = step["assistant_message"]
        state["messages"].append(
            {
                "role": "assistant",
                "content": assistant_msg["content"],
                "tool_calls": assistant_msg.get("tool_calls", []),
            }
        )
        for r in tool_results:
            state["messages"].append(
                {"role": "tool", "tool_call_id": r["id"], "content": r["content"]}
            )

    def append_final(self, state: dict[str, Any], text: str) -> None:
        state["messages"].append({"role": "assistant", "content": text})


class AnthropicProvider:
    """Native Anthropic adapter (format differs from OpenAI)."""

    def __init__(self, model: str, api_key: str | None, base_url: str | None = None) -> None:
        self.model = model
        self._client = Anthropic(api_key=api_key, base_url=base_url)

    def start(self, prompt: str) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        return {"messages": messages, "prompt_tokens": 0, "completion_tokens": 0}

    def step(self, state: dict[str, Any]) -> dict[str, Any]:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=state["messages"],
            tools=_anthropic_tools(),
        )

        tool_calls: list[dict[str, Any]] = []
        text_parts: list[str] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    {"id": block.id, "name": block.name, "arguments": block.input}
                )

        usage = response.usage
        return {
            "assistant_content_blocks": [b.model_dump() for b in response.content],
            "tool_calls": tool_calls,
            "final_text": None if tool_calls else "".join(text_parts),
            "prompt_tokens": getattr(usage, "input_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "output_tokens", 0) or 0,
        }

    def append_tool_results(
        self,
        state: dict[str, Any],
        step: dict[str, Any],
        tool_results: list[dict[str, Any]],
    ) -> None:
        state["messages"].append(
            {"role": "assistant", "content": step["assistant_content_blocks"]}
        )
        state["messages"].append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r["id"],
                        "content": r["content"],
                    }
                    for r in tool_results
                ],
            }
        )

    def append_final(self, state: dict[str, Any], text: str) -> None:
        state["messages"].append({"role": "assistant", "content": text})