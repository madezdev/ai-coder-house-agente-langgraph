"""Edge cases: odd tool arguments, malformed model output, concurrent turns and demo failures."""

import argparse
import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from order_agent import demo
from order_agent.graph import build_graph, context_window
from order_agent.runner import config_for, run_turn
from order_agent.settings import Settings
from order_agent.tools import buscar_cliente, buscar_pedidos
from tests.fakes import ScriptedChatModel, answer, calls

QUESTION = "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"


def tool_message(tool, **args) -> ToolMessage:
    return tool.invoke({"name": tool.name, "args": args, "id": "call_edge", "type": "tool_call"})


def malformed_call() -> AIMessage:
    """What ChatOpenAI returns when the tool arguments it got are not valid JSON."""
    return AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "type": "invalid_tool_call",
                "id": "call_malformed",
                "name": "buscar_cliente",
                "args": '{"cliente_id": 10',
                "error": "Expecting ',' delimiter",
            }
        ],
    )


def unanswered_calls(prompt: list) -> set[str]:
    """Ids of tool calls (valid or malformed) in the prompt that have no ToolMessage."""
    answered = {m.tool_call_id for m in prompt if isinstance(m, ToolMessage)}
    requested = set()
    for message in prompt:
        if isinstance(message, AIMessage):
            requested |= {call["id"] for call in message.tool_calls}
            requested |= {call["id"] for call in message.invalid_tool_calls}
    return requested - answered


class ToolsEdgeCaseTest(unittest.TestCase):
    def test_name_made_only_of_accent_marks_does_not_match_every_customer(self):
        # A lone combining accent survives strip() and folds to "", which is in every name.
        result = tool_message(buscar_cliente, nombre="́")
        self.assertEqual(result.status, "error")
        self.assertNotIn("coincide con 5 clientes", result.text)
        self.assertNotIn("Diego Ruiz", result.text)

    def test_extra_spaces_inside_the_name_still_find_the_customer(self):
        result = tool_message(buscar_cliente, nombre="Bruno  Díaz")
        self.assertEqual(result.status, "success", result.text)
        self.assertEqual(json.loads(result.text)["id"], 102)

    def test_account_with_lookalike_unicode_characters_is_not_a_real_account(self):
        lookalikes = (
            "CTA‐8K2M",  # Unicode hyphen
            "СТА-8K2M",  # Cyrillic letters that look like C, T, A
            "CTA-８K２M",  # fullwidth digits
        )
        for account in lookalikes:
            with self.subTest(account=account):
                result = tool_message(buscar_pedidos, cuenta=account)
                self.assertEqual(result.status, "error")
                self.assertNotIn("P-5042", result.text)


class GraphEdgeCaseTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.db = str(self.tmp / "checkpoints.sqlite")

    async def test_customer_number_beyond_64_bits_ends_in_an_error_the_model_reads(self):
        # The user typed a 21-digit customer number and the model passed it through as is.
        clarification = "No encuentro ese cliente. ¿Podés confirmar el número?"
        model = ScriptedChatModel(
            script=[calls(("buscar_cliente", {"cliente_id": 10**20})), answer(clarification)]
        )
        async with AsyncSqliteSaver.from_conn_string(self.db) as saver:
            graph = build_graph(model, checkpointer=saver)
            turn = await run_turn(graph, "¿Y el cliente 100000000000000000000?", "h")

        self.assertTrue(turn.steps[1]["error"])
        self.assertEqual(turn.answer, clarification)

    async def test_arguments_of_the_wrong_type_come_back_as_errors_and_the_model_retries(self):
        model = ScriptedChatModel(
            script=[
                calls(("buscar_pedidos", {"cuenta": 102})),
                calls(("buscar_cliente", {"cliente_id": "CTA-8K2M"})),
                calls(("buscar_cliente", {"cliente_id": 102})),
                calls(("buscar_pedidos", {"cuenta": "CTA-8K2M"})),
                answer("Tuvo 3 pedidos por $126.250."),
            ]
        )
        turn = await run_turn(build_graph(model, checkpointer=InMemorySaver()), QUESTION, "h")

        self.assertFalse(turn.stopped_by_limit)
        self.assertEqual([turn.steps[i]["error"] for i in (1, 3, 5, 7)], [True, True, False, False])
        self.assertEqual(model.prompts[1][-1].status, "error")
        self.assertEqual(turn.answer, "Tuvo 3 pedidos por $126.250.")

    async def test_malformed_tool_call_does_not_end_the_turn_with_an_empty_answer(self):
        model = ScriptedChatModel(
            script=[malformed_call(), answer("El cliente 102 tuvo 3 pedidos.")]
        )
        turn = await run_turn(build_graph(model, checkpointer=InMemorySaver()), QUESTION, "h")
        self.assertNotEqual(turn.answer.strip(), "")

    async def test_malformed_tool_call_is_not_sent_again_without_a_result(self):
        # ChatOpenAI sends invalid_tool_calls as tool_calls; the API rejects any of them
        # that is not followed by its tool message, so the thread could not go on.
        model = ScriptedChatModel(
            script=[malformed_call(), answer("Primera respuesta"), answer("Segunda respuesta")]
        )
        async with AsyncSqliteSaver.from_conn_string(self.db) as saver:
            graph = build_graph(model, checkpointer=saver)
            await run_turn(graph, QUESTION, "h")
            await run_turn(graph, "¿y el último?", "h")

        self.assertEqual(unanswered_calls(model.prompts[-1]), set())

    async def test_two_turns_at_once_on_one_thread_keep_both_questions(self):
        model = ScriptedChatModel(script=[answer("Respuesta A"), answer("Respuesta B")])
        async with AsyncSqliteSaver.from_conn_string(self.db) as saver:
            graph = build_graph(model, checkpointer=saver)
            await asyncio.gather(
                run_turn(graph, "Pregunta A", "h"), run_turn(graph, "Pregunta B", "h")
            )
            stored = (await graph.aget_state(config_for("h"))).values["messages"]

        stored_texts = [message.text for message in stored]
        self.assertIn("Pregunta A", stored_texts)
        self.assertIn("Pregunta B", stored_texts)


class ContextWindowEdgeCaseTest(unittest.TestCase):
    @staticmethod
    def history() -> list:
        """Parallel calls, a turn cut before its tool ran, one cut after, and the current turn."""
        parallel = calls(
            ("buscar_cliente", {"cliente_id": 102}), ("buscar_cliente", {"nombre": "Ana"})
        )
        cut_open = calls(("buscar_pedidos", {"cuenta": "102"}))
        cut_closed = calls(("buscar_pedidos", {"cuenta": "CTA-8K2M"}))
        current = calls(
            ("buscar_cliente", {"cliente_id": 101}), ("buscar_cliente", {"cliente_id": 103})
        )
        return [
            HumanMessage("Pregunta 1 " + "x" * 120),
            parallel,
            *[ToolMessage("y" * 150, tool_call_id=c["id"]) for c in parallel.tool_calls],
            answer("Respuesta 1"),
            HumanMessage("Pregunta 2 " + "x" * 120),
            cut_open,
            HumanMessage("Pregunta 3 " + "x" * 120),
            cut_closed,
            ToolMessage("z" * 150, tool_call_id=cut_closed.tool_calls[0]["id"]),
            HumanMessage("Pregunta 4"),
            current,
            *[ToolMessage("w" * 150, tool_call_id=c["id"]) for c in current.tool_calls],
        ]

    def test_every_budget_keeps_calls_next_to_results_and_ends_on_the_last_observation(self):
        messages = self.history()
        for budget in range(1, 700, 7):
            with self.subTest(budget=budget):
                window = context_window(messages, max_tokens=budget)
                self.assertIsInstance(window[0], HumanMessage)
                self.assertIs(window[-1], messages[-1])
                self.assertIn(messages[-4], window)  # the current question
                self.assertEqual(unanswered_calls(window), set())
                called = {c["id"] for m in window if isinstance(m, AIMessage) for c in m.tool_calls}
                results = {m.tool_call_id for m in window if isinstance(m, ToolMessage)}
                self.assertLessEqual(results, called)


class FailingModel(ScriptedChatModel):
    """Answers from the script and then fails like an API that is down."""

    def _reply(self, messages) -> ChatResult:
        if not self.script:
            raise ConnectionError("Connection error.")
        return super()._reply(messages)


class DemoEdgeCaseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_thread_id_with_a_trailing_newline_is_rejected(self):
        # re.match with "$" also matches right before a final newline.
        for bad in ("demo\n", "demo-102\n"):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                demo.thread_id_arg(bad)

    def test_trace_of_the_first_turn_is_kept_when_the_model_fails_on_the_follow_up(self):
        model = FailingModel(
            script=[
                calls(("buscar_cliente", {"cliente_id": 102})),
                calls(("buscar_pedidos", {"cuenta": "CTA-8K2M"})),
                answer("El cliente 102 tuvo 3 pedidos por $126.250."),
            ]
        )
        settings = Settings("sk-test", "fake", None, self.tmp / "checkpoints.sqlite")
        traces = self.tmp / "trazas"
        with (
            mock.patch.object(demo, "settings_from_env", return_value=settings),
            mock.patch.object(demo, "chat_model_for", return_value=model),
            mock.patch.object(demo, "TRACES_DIR", traces),
            self.assertLogs("order_agent.demo", level="INFO"),
        ):
            try:
                demo.asyncio.run(demo.run_demo("demo-falla"))
            except ConnectionError:
                pass

        trace = traces / "demo-falla.json"
        self.assertTrue(trace.is_file(), "the completed first turn left no trace")
        first = json.loads(trace.read_text(encoding="utf-8"))["turnos"][0]
        self.assertIn("126.250", first["answer"])


if __name__ == "__main__":
    unittest.main()
