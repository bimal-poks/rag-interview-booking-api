import json
from dataclasses import dataclass
from typing import Any, Protocol

from openai import OpenAI


@dataclass(frozen=True)
class LLMReply:
    content: str
    tool_arguments: dict[str, Any] | None = None


class LLM(Protocol):
    def complete(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> LLMReply: ...


class OpenAICompatibleLLM:
    """Works with Groq, OpenAI, or any OpenAI-compatible endpoint."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=30)
        self._model = model

    def complete(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> LLMReply:
        kwargs: dict[str, Any] = {"model": self._model, "messages": messages, "temperature": 0.1}
        if tools:
            kwargs["tools"] = tools
        message = self._client.chat.completions.create(**kwargs).choices[0].message
        arguments: dict[str, Any] | None = None
        if message.tool_calls:
            try:
                arguments = json.loads(message.tool_calls[0].function.arguments)
            except json.JSONDecodeError:
                arguments = {}  # fails validation, so the user is asked again
        return LLMReply(content=message.content or "", tool_arguments=arguments)
