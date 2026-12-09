"""Runs one turn of a thread with astream and records each ReAct step as it happens."""

import asyncio
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from order_agent.graph import RECURSION_LIMIT

ACTION = "accion"
OBSERVATION = "observacion"
ANSWER = "respuesta"

# Two turns at once on one thread would start from the same checkpoint, and the second write
# would drop the first turn's messages. Turns of a thread run one after another.
_thread_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


@dataclass
class Turn:
    thread_id: str
    question: str
    answer: str = ""
    steps: list[dict] = field(default_factory=list)
    stopped_by_limit: bool = False
    seconds: float = 0.0

    @property
    def tool_calls(self) -> int:
        return sum(1 for step in self.steps if step["tipo"] == OBSERVATION)


def config_for(thread_id: str, recursion_limit: int = RECURSION_LIMIT) -> RunnableConfig:
    """recursion_limit goes at the top level of the config, not under configurable."""
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}


def _tokens(message: AIMessage) -> dict | None:
    usage = message.usage_metadata
    if not usage:
        return None
    return {key: usage.get(key, 0) for key in ("input_tokens", "output_tokens", "total_tokens")}


def describe(message: AnyMessage, number: int) -> dict:
    """One trace step: the model acting (thought + tool calls) or answering, or a tool result."""
    if isinstance(message, ToolMessage):
        return {
            "paso": number,
            "tipo": OBSERVATION,
            "herramienta": message.name,
            "id": message.tool_call_id,
            "resultado": message.text,
            "error": message.status == "error",
        }
    if isinstance(message, AIMessage) and (message.tool_calls or message.invalid_tool_calls):
        # The args of a malformed call are the text the model wrote, not a dict.
        return {
            "paso": number,
            "tipo": ACTION,
            "razonamiento": message.text,
            "llamadas": [
                {"herramienta": call["name"], "args": call["args"], "id": call["id"]}
                for call in [*message.tool_calls, *message.invalid_tool_calls]
            ],
            "tokens": _tokens(message),
        }
    return {
        "paso": number,
        "tipo": ANSWER,
        "texto": message.text,
        "tokens": _tokens(message) if isinstance(message, AIMessage) else None,
    }


def _lock_for(thread_id: str) -> asyncio.Lock:
    lock = _thread_locks.get(thread_id)
    if lock is None:
        lock = _thread_locks[thread_id] = asyncio.Lock()
    return lock


async def _stream(
    graph: CompiledStateGraph,
    turn: Turn,
    recursion_limit: int,
    on_step: Callable[[dict], None] | None,
) -> None:
    async for update in graph.astream(
        {"messages": [HumanMessage(turn.question)]},
        config_for(turn.thread_id, recursion_limit),
        stream_mode="updates",
    ):
        for output in update.values():
            for message in (output or {}).get("messages", []):
                step = describe(message, len(turn.steps) + 1)
                turn.steps.append(step)
                if on_step:
                    on_step(step)


async def run_turn(
    graph: CompiledStateGraph,
    question: str,
    thread_id: str,
    recursion_limit: int = RECURSION_LIMIT,
    on_step: Callable[[dict], None] | None = None,
) -> Turn:
    """Sends the question to the thread; the checkpointer brings back the earlier turns."""
    turn = Turn(thread_id=thread_id, question=question)
    started = time.perf_counter()
    try:
        async with _lock_for(thread_id):
            await _stream(graph, turn, recursion_limit, on_step)
    except GraphRecursionError:
        turn.stopped_by_limit = True
        turn.answer = (
            f"No pude resolver la consulta en {recursion_limit} pasos del grafo y corté el ciclo. "
            "¿Podés reformularla o darme más datos?"
        )
    else:
        answers = [step["texto"] for step in turn.steps if step["tipo"] == ANSWER]
        turn.answer = answers[-1] if answers else ""
    turn.seconds = round(time.perf_counter() - started, 2)
    return turn
