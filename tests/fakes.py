"""A chat model that answers from a script and records every prompt it got: no network."""

from itertools import count
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

_call_ids = count(1)


def calls(*tool_calls: tuple[str, dict], text: str = "") -> AIMessage:
    """The model asking for one or more tools, each with a fresh call id."""
    return AIMessage(
        content=text,
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{next(_call_ids)}", "type": "tool_call"}
            for name, args in tool_calls
        ],
    )


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)


class ScriptedChatModel(BaseChatModel):
    script: list[AIMessage]
    # When the script runs out, the model keeps asking for this tool call (a model stuck in
    # the loop); without it, running out is a test error.
    loop: tuple[str, dict] | None = None
    prompts: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        self.bound_tools = [tool.name for tool in tools]
        return self

    def _reply(self, messages: list[BaseMessage]) -> ChatResult:
        self.prompts.append(list(messages))
        if self.script:
            message = self.script.pop(0)
        elif self.loop:
            message = calls(self.loop)
        else:
            raise AssertionError(f"The script ran out at prompt {len(self.prompts)}")
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        return self._reply(messages)

    async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        return self._reply(messages)
