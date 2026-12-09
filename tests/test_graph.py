"""The ReAct cycle with a scripted model: tool loop, errors, memory per thread and limits."""

import shutil
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError

from order_agent.graph import (
    RECURSION_LIMIT,
    SYSTEM_PROMPT,
    build_graph,
    context_window,
    drop_unanswered_tool_calls,
)
from order_agent.runner import ACTION, ANSWER, OBSERVATION, config_for, run_turn
from tests.fakes import ScriptedChatModel, answer, calls

QUESTION = "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"


def two_lookups(final: str = "Tuvo 3 pedidos por $126.250.") -> list[AIMessage]:
    return [
        calls(("buscar_cliente", {"cliente_id": 102}), text="Busco la cuenta del cliente 102."),
        calls(("buscar_pedidos", {"cuenta": "CTA-8K2M"})),
        answer(final),
    ]


def texts(prompt: list) -> str:
    return "\n".join(message.text for message in prompt)


class ReactCycleTest(unittest.IsolatedAsyncioTestCase):
    async def test_answers_after_two_tool_calls_in_a_loop(self):
        model = ScriptedChatModel(script=two_lookups())
        graph = build_graph(model, checkpointer=InMemorySaver())

        turn = await run_turn(graph, QUESTION, "hilo-1")

        self.assertEqual(model.bound_tools, ["buscar_cliente", "buscar_pedidos"])
        self.assertEqual(
            [step["tipo"] for step in turn.steps],
            [ACTION, OBSERVATION, ACTION, OBSERVATION, ANSWER],
        )
        self.assertEqual(turn.tool_calls, 2)
        self.assertEqual(turn.answer, "Tuvo 3 pedidos por $126.250.")
        self.assertFalse(turn.stopped_by_limit)
        self.assertEqual(turn.steps[0]["razonamiento"], "Busco la cuenta del cliente 102.")
        # The model went back three times, and each time it saw the previous observation.
        self.assertEqual(len(model.prompts), 3)
        self.assertIn('"cuenta": "CTA-8K2M"', model.prompts[1][-1].text)
        self.assertIn('"cantidad": 3', model.prompts[2][-1].text)

    async def test_prompt_starts_with_the_system_instructions(self):
        model = ScriptedChatModel(script=[answer("Hola")])
        await run_turn(build_graph(model, checkpointer=InMemorySaver()), "Hola", "hilo-1")
        first = model.prompts[0][0]
        self.assertIsInstance(first, SystemMessage)
        self.assertEqual(first.text, SYSTEM_PROMPT)

    async def test_tool_error_goes_back_to_the_model_which_retries(self):
        model = ScriptedChatModel(
            script=[calls(("buscar_pedidos", {"cuenta": "102"})), *two_lookups()]
        )
        graph = build_graph(model, checkpointer=InMemorySaver())

        turn = await run_turn(graph, QUESTION, "hilo-1")

        self.assertTrue(turn.steps[1]["error"])
        error = model.prompts[1][-1]
        self.assertIsInstance(error, ToolMessage)
        self.assertEqual(error.status, "error")
        self.assertIn("buscar_cliente", error.text)
        self.assertEqual(turn.tool_calls, 3)
        self.assertFalse(any(step["error"] for step in turn.steps[2:] if "error" in step))
        self.assertEqual(turn.answer, "Tuvo 3 pedidos por $126.250.")

    async def test_unknown_customer_ends_in_a_clarifying_question(self):
        clarification = "No encuentro el cliente 999. ¿Podés confirmar el número?"
        model = ScriptedChatModel(
            script=[calls(("buscar_cliente", {"cliente_id": 999})), answer(clarification)]
        )
        turn = await run_turn(build_graph(model, checkpointer=InMemorySaver()), "¿Y el 999?", "h")
        self.assertTrue(turn.steps[1]["error"])
        self.assertIn("no existe el cliente 999", model.prompts[1][-1].text)
        self.assertEqual(turn.answer, clarification)


class MemoryTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.db = str(self.tmp / "checkpoints.sqlite")

    async def test_follow_up_sees_the_thread_and_other_threads_do_not(self):
        model = ScriptedChatModel(
            script=[*two_lookups(), answer("El último es P-5042."), answer("¿De qué cliente?")]
        )
        async with AsyncSqliteSaver.from_conn_string(self.db) as saver:
            graph = build_graph(model, checkpointer=saver)
            await run_turn(graph, QUESTION, "hilo-a")
            follow_up = await run_turn(graph, "¿y el último?", "hilo-a")
            other = await run_turn(graph, "¿y el último?", "hilo-b")

            stored_a = (await graph.aget_state(config_for("hilo-a"))).values["messages"]
            stored_b = (await graph.aget_state(config_for("hilo-b"))).values["messages"]

        self.assertEqual(follow_up.answer, "El último es P-5042.")
        follow_up_prompt = texts(model.prompts[3])
        self.assertIn(QUESTION, follow_up_prompt)
        self.assertIn("P-5042", follow_up_prompt)
        self.assertEqual(other.answer, "¿De qué cliente?")
        self.assertNotIn(QUESTION, texts(model.prompts[4]))
        self.assertEqual((len(stored_a), len(stored_b)), (8, 2))

    async def test_memory_is_read_back_from_disk_by_a_new_checkpointer(self):
        model = ScriptedChatModel(script=[*two_lookups(), answer("El último es P-5042.")])
        async with AsyncSqliteSaver.from_conn_string(self.db) as saver:
            await run_turn(build_graph(model, checkpointer=saver), QUESTION, "hilo-a")

        async with AsyncSqliteSaver.from_conn_string(self.db) as reopened:
            await run_turn(build_graph(model, checkpointer=reopened), "¿y el último?", "hilo-a")

        self.assertIn(QUESTION, texts(model.prompts[-1]))
        self.assertIn('"cantidad": 3', texts(model.prompts[-1]))


class RecursionLimitTest(unittest.IsolatedAsyncioTestCase):
    def stuck_model(self) -> ScriptedChatModel:
        return ScriptedChatModel(script=[], loop=("buscar_pedidos", {"cuenta": "102"}))

    async def test_ainvoke_raises_when_the_model_never_stops_calling_tools(self):
        graph = build_graph(self.stuck_model(), checkpointer=InMemorySaver())
        with self.assertRaises(GraphRecursionError):
            await graph.ainvoke(
                {"messages": [HumanMessage(QUESTION)]}, config_for("hilo-1", RECURSION_LIMIT)
            )

    async def test_run_turn_cuts_the_loop_at_ten_steps_and_says_so(self):
        model = self.stuck_model()
        turn = await run_turn(build_graph(model, checkpointer=InMemorySaver()), QUESTION, "h")
        self.assertTrue(turn.stopped_by_limit)
        self.assertEqual(len(turn.steps), RECURSION_LIMIT)
        self.assertEqual(len(model.prompts), 5)
        self.assertIn("10 pasos", turn.answer)

    async def test_thread_still_works_after_a_cut_that_left_a_tool_call_open(self):
        model = self.stuck_model()
        graph = build_graph(model, checkpointer=InMemorySaver())
        # An odd limit stops right after the model asks for a tool, before the tool runs.
        await run_turn(graph, QUESTION, "h", recursion_limit=9)
        stored = (await graph.aget_state(config_for("h"))).values["messages"]
        self.assertTrue(stored[-1].tool_calls)

        model.loop = None
        model.script = [answer("Listo")]
        turn = await run_turn(graph, "¿Seguimos?", "h")

        self.assertEqual(turn.answer, "Listo")
        sent = model.prompts[-1]
        sent_calls = {c["id"] for m in sent if isinstance(m, AIMessage) for c in m.tool_calls}
        self.assertNotIn(stored[-1].tool_calls[0]["id"], sent_calls)


class ContextWindowTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def history(turns: int) -> list:
        messages = []
        for number in range(turns):
            call = calls(("buscar_cliente", {"cliente_id": 100 + number}))
            messages += [
                HumanMessage(f"Pregunta {number} " + "x" * 200),
                call,
                ToolMessage("y" * 200, tool_call_id=call.tool_calls[0]["id"]),
                answer(f"Respuesta {number}"),
            ]
        return messages

    def test_keeps_the_last_messages_under_the_budget_from_a_question(self):
        messages = [*self.history(10), HumanMessage("¿y el último?")]
        window = context_window(messages, max_tokens=400)
        self.assertLessEqual(count_tokens_approximately(window), 400)
        self.assertLess(len(window), len(messages))
        self.assertIsInstance(window[0], HumanMessage)
        self.assertEqual(window[-1].text, "¿y el último?")

    def test_current_turn_goes_whole_when_it_alone_exceeds_the_budget(self):
        messages = self.history(2)[:-1]  # last turn waiting on the model after its tool result
        window = context_window(messages, max_tokens=10)
        self.assertEqual(window, messages[4:])

    def test_drops_tool_calls_without_a_result(self):
        open_call = calls(("buscar_cliente", {"cliente_id": 1}))
        messages = [*self.history(1), HumanMessage("a"), open_call, HumanMessage("b")]
        self.assertEqual(drop_unanswered_tool_calls(messages), [*messages[:5], messages[6]])

    async def test_model_gets_a_trimmed_prompt_while_the_state_keeps_everything(self):
        model = ScriptedChatModel(script=[answer("ok")])
        graph = build_graph(model, checkpointer=InMemorySaver(), max_context_tokens=400)
        config = config_for("h")
        await graph.aupdate_state(config, {"messages": self.history(10)})

        await run_turn(graph, "¿y el último?", "h")

        stored = (await graph.aget_state(config)).values["messages"]
        self.assertEqual(len(stored), 42)
        self.assertLessEqual(count_tokens_approximately(model.prompts[0][1:]), 400)
        self.assertNotIn("Pregunta 0", texts(model.prompts[0]))


if __name__ == "__main__":
    unittest.main()
