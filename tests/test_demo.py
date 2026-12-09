"""Settings, trace files and the demo script end to end with a scripted model."""

import argparse
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from order_agent import demo
from order_agent.runner import ACTION, ANSWER, OBSERVATION, Turn
from order_agent.settings import (
    DEFAULT_MODEL,
    ROOT,
    Settings,
    chat_model_for,
    settings_from_env,
)
from order_agent.trace import format_log, format_step, write_trace
from tests.fakes import ScriptedChatModel, answer, calls


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def env(self, text: str) -> Path:
        path = self.tmp / ".env"
        path.write_text(text, encoding="utf-8")
        return path


class SettingsTest(TempDirTestCase):
    def test_defaults_when_only_the_key_is_set(self):
        settings = settings_from_env(self.env("OPENAI_API_KEY= sk-test \n"))
        self.assertEqual(settings.openai_api_key, "sk-test")
        self.assertEqual(settings.model, DEFAULT_MODEL)
        self.assertIsNone(settings.reasoning_effort)
        self.assertEqual(settings.checkpoint_db, ROOT / "checkpoints.sqlite")

    def test_reads_model_effort_and_database(self):
        settings = settings_from_env(
            self.env(
                "OPENAI_API_KEY=sk-test\nLLM_MODEL=gpt-6-luna\nLLM_REASONING_EFFORT=None\n"
                f"CHECKPOINT_DB={self.tmp / 'memoria.sqlite'}\n"
            )
        )
        self.assertEqual((settings.model, settings.reasoning_effort), ("gpt-6-luna", "none"))
        self.assertEqual(settings.checkpoint_db, self.tmp / "memoria.sqlite")

    def test_missing_file_or_key_and_bad_effort_are_explained(self):
        cases = {
            "Falta nada.env": self.tmp / "nada.env",
            "Falta OPENAI_API_KEY": self.env("OPENAI_API_KEY=\n"),
        }
        for message, path in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                settings_from_env(path)
        with self.assertRaisesRegex(ValueError, "LLM_REASONING_EFFORT"):
            settings_from_env(self.env("OPENAI_API_KEY=sk\nLLM_REASONING_EFFORT=turbo\n"))

    def test_key_stays_out_of_repr(self):
        settings = Settings("sk-secret", DEFAULT_MODEL, None, ROOT / "x.sqlite")
        self.assertNotIn("sk-secret", repr(settings))

    def test_chat_model_uses_temperature_or_reasoning_effort(self):
        plain = chat_model_for(Settings("sk-test", "gpt-4o-mini", None, ROOT / "x.sqlite"))
        self.assertEqual((plain.model_name, plain.temperature), ("gpt-4o-mini", 0))
        self.assertIsNone(plain.reasoning_effort)
        reasoning = chat_model_for(Settings("sk-test", "gpt-6-luna", "none", ROOT / "x.sqlite"))
        self.assertEqual(reasoning.reasoning_effort, "none")
        self.assertIsNone(reasoning.temperature)


class TraceTest(TempDirTestCase):
    def turn(self) -> Turn:
        steps = [
            {
                "paso": 1,
                "tipo": ACTION,
                "razonamiento": "Busco la cuenta.",
                "llamadas": [
                    {"herramienta": "buscar_cliente", "args": {"cliente_id": 102}, "id": "c1"}
                ],
                "tokens": None,
            },
            {
                "paso": 2,
                "tipo": OBSERVATION,
                "herramienta": "buscar_cliente",
                "id": "c1",
                "resultado": "Error: no existe",
                "error": True,
            },
            {"paso": 3, "tipo": ANSWER, "texto": "¿Qué número?", "tokens": None},
        ]
        return Turn("hilo-1", "¿Y el cliente?", "¿Qué número?", steps, False, 0.5)

    def test_steps_read_as_thought_action_observation_answer(self):
        lines = [format_step(step) for step in self.turn().steps]
        self.assertEqual(lines[0].splitlines()[0], " 1. Razonamiento: Busco la cuenta.")
        self.assertIn('Acción: buscar_cliente({"cliente_id": 102})', lines[0])
        self.assertEqual(lines[1], " 2. Observación con error [buscar_cliente]: Error: no existe")
        self.assertEqual(lines[2], " 3. Respuesta: ¿Qué número?")

    def test_writes_json_and_log_with_every_turn(self):
        meta = {"hilo": "hilo-1", "modelo": "fake"}
        json_path, log_path = write_trace(self.tmp / "trazas", "hilo-1", meta, [self.turn()])
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["modelo"], "fake")
        self.assertEqual(len(payload["turnos"][0]["steps"]), 3)
        self.assertEqual(log_path.read_text(encoding="utf-8"), format_log(meta, [self.turn()]))
        self.assertIn("(1 llamadas a herramientas, 0.5 s)", log_path.read_text(encoding="utf-8"))


class DemoTest(TempDirTestCase):
    def test_runs_both_questions_in_one_thread_and_saves_the_trace(self):
        model = ScriptedChatModel(
            script=[
                calls(("buscar_cliente", {"cliente_id": 102})),
                calls(("buscar_pedidos", {"cuenta": "CTA-8K2M"})),
                answer("El cliente 102 tuvo 3 pedidos por $126.250."),
                answer("El último fue P-5042, del 2026-11-21, por $62.300."),
            ]
        )
        settings = Settings("sk-test", "fake", None, self.tmp / "checkpoints.sqlite")
        with (
            mock.patch.object(demo, "settings_from_env", return_value=settings),
            mock.patch.object(demo, "chat_model_for", return_value=model),
            mock.patch.object(demo, "TRACES_DIR", self.tmp / "trazas"),
            self.assertLogs("order_agent.demo", level="INFO"),
        ):
            demo.asyncio.run(demo.run_demo("demo-test"))

        payload = json.loads((self.tmp / "trazas" / "demo-test.json").read_text(encoding="utf-8"))
        first, follow_up = payload["turnos"]
        self.assertEqual([first["question"], follow_up["question"]], list(demo.QUESTIONS))
        self.assertEqual(sum(s["tipo"] == OBSERVATION for s in first["steps"]), 2)
        self.assertIn("P-5042", follow_up["answer"])
        self.assertEqual(payload["mensajes_en_el_hilo"], 8)
        self.assertNotIn(str(self.tmp), payload["checkpointer"])
        self.assertTrue((self.tmp / "trazas" / "demo-test.log").is_file())
        # The follow-up was answered from the thread that the reopened checkpointer read back.
        self.assertIn(demo.QUESTIONS[0], "\n".join(m.text for m in model.prompts[-1]))

    def test_thread_id_cannot_leave_the_traces_folder(self):
        self.assertEqual(demo.thread_id_arg("demo-102"), "demo-102")
        for bad in ("../fuera", "a/b", "", "x" * 65):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                demo.thread_id_arg(bad)


if __name__ == "__main__":
    unittest.main()
