"""Cyclic ReAct graph: the model decides, the tools act, and the loop repeats until it answers.

START -> modelo --tools_condition--> tools -> modelo -> ... -> END
"""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from order_agent.tools import TOOLS

MODEL_NODE = "modelo"
TOOLS_NODE = "tools"  # the name tools_condition routes to
# Two lookups cost five steps (modelo, tools, modelo, tools, modelo); ten leave room for a
# retry after an error and still cut a model that keeps calling tools.
RECURSION_LIMIT = 10
# The checkpoint keeps the whole thread; the model only sees the last messages that fit here.
CONTEXT_MAX_TOKENS = 3000

SYSTEM_PROMPT = """Sos el asistente de atención al cliente de una tienda online.
Respondés sobre clientes y pedidos solo con lo que devuelven las herramientas: no inventes datos.

- Para ver los pedidos de un cliente necesitás su cuenta (CTA-XXXX): buscala primero con \
buscar_cliente.
- Antes de llamar a una herramienta, escribí en una línea qué vas a buscar y para qué.
- Si una herramienta devuelve un texto que empieza con "Error:", leelo. Si podés corregir el dato, \
reintentá con el dato corregido; si falta información o hay ambigüedad, pedile al usuario una \
aclaración concreta en vez de adivinar.
- Las preguntas de seguimiento ("¿y el último?") se refieren al cliente de la conversación.
- Respondé en español, breve, con los montos en pesos (ARS) y las fechas de los pedidos."""


class AgentState(MessagesState):
    """State of one conversation thread.

    MessagesState brings the `messages` key with the add_messages reducer: each node returns
    only its new messages and the reducer appends them, so the history of the thread
    (questions, tool calls, observations and answers) builds up turn after turn.
    """


def drop_unanswered_tool_calls(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Leaves out tool calls without a result, which the chat API rejects.

    A run cut by recursion_limit can stop right after the model asked for a tool, and the
    checkpoint keeps that call without its ToolMessage.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    dropped: set[str] = set()
    kept: list[AnyMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and any(
            call["id"] not in answered for call in message.tool_calls
        ):
            dropped.update(call["id"] for call in message.tool_calls)
            continue
        if isinstance(message, ToolMessage) and message.tool_call_id in dropped:
            continue
        kept.append(message)
    return kept


def context_window(
    messages: Sequence[AnyMessage], max_tokens: int = CONTEXT_MAX_TOKENS
) -> list[AnyMessage]:
    """The last messages that fit in max_tokens, starting on a question of the user.

    Starting on a HumanMessage keeps every tool call next to its result. If the current turn
    alone does not fit, it goes whole: the model needs it to answer.
    """
    history = drop_unanswered_tool_calls(messages)
    window = trim_messages(
        history,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=max_tokens,
        start_on="human",
        end_on=("human", "tool"),
    )
    if window:
        return window
    last_question = max(
        (i for i, message in enumerate(history) if isinstance(message, HumanMessage)), default=0
    )
    return history[last_question:]


def build_graph(
    llm: BaseChatModel,
    tools: Sequence[BaseTool] = TOOLS,
    checkpointer: BaseCheckpointSaver | None = None,
    max_context_tokens: int = CONTEXT_MAX_TOKENS,
) -> CompiledStateGraph:
    llm_with_tools = llm.bind_tools(tools)

    async def call_model(state: AgentState) -> dict:
        prompt = [
            SystemMessage(SYSTEM_PROMPT),
            *context_window(state["messages"], max_context_tokens),
        ]
        return {"messages": [await llm_with_tools.ainvoke(prompt)]}

    builder = StateGraph(AgentState)
    builder.add_node(MODEL_NODE, call_model)
    builder.add_node(TOOLS_NODE, ToolNode(tools))
    builder.add_edge(START, MODEL_NODE)
    builder.add_conditional_edges(MODEL_NODE, tools_condition)
    builder.add_edge(TOOLS_NODE, MODEL_NODE)
    return builder.compile(checkpointer=checkpointer)
