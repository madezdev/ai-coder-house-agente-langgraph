"""Tools over the simulated database: lookups, and errors the model can act on."""

import json
import unittest

from langchain_core.messages import ToolMessage

from order_agent.tools import TOOLS, buscar_cliente, buscar_pedidos


def tool_message(tool, **args) -> ToolMessage:
    """Calls the tool the way ToolNode does, with a tool call, so errors become messages."""
    return tool.invoke({"name": tool.name, "args": args, "id": "call_test", "type": "tool_call"})


class BuscarClienteTest(unittest.TestCase):
    def test_finds_customer_by_number_with_account(self):
        customer = json.loads(buscar_cliente.invoke({"cliente_id": 102}))
        self.assertEqual(customer["nombre"], "Bruno Díaz")
        self.assertEqual(customer["cuenta"], "CTA-8K2M")

    def test_finds_customer_by_name_ignoring_case_and_accents(self):
        customer = json.loads(buscar_cliente.invoke({"nombre": "  DIAZ "}))
        self.assertEqual(customer["id"], 102)

    def test_number_wins_over_name(self):
        customer = json.loads(buscar_cliente.invoke({"cliente_id": 101, "nombre": "Bruno"}))
        self.assertEqual(customer["id"], 101)

    def test_unknown_customer_is_an_error_message_not_an_exception(self):
        message = tool_message(buscar_cliente, cliente_id=999)
        self.assertEqual(message.status, "error")
        self.assertTrue(message.text.startswith("Error: no existe el cliente 999"))
        self.assertIn("confirme el número", message.text)

    def test_non_positive_number_is_rejected(self):
        message = tool_message(buscar_cliente, cliente_id=0)
        self.assertEqual(message.status, "error")
        self.assertIn("entero positivo", message.text)

    def test_missing_number_and_name_asks_for_one(self):
        for args in ({}, {"nombre": "   "}):
            with self.subTest(args=args):
                message = tool_message(buscar_cliente, **args)
                self.assertEqual(message.status, "error")
                self.assertIn("dato incompleto", message.text)

    def test_ambiguous_name_lists_candidates_for_clarification(self):
        message = tool_message(buscar_cliente, nombre="bruno")
        self.assertEqual(message.status, "error")
        self.assertIn("102 Bruno Díaz", message.text)
        self.assertIn("104 Bruno Fernández", message.text)
        self.assertIn("aclare", message.text)

    def test_unknown_name_is_an_error(self):
        message = tool_message(buscar_cliente, nombre="Zoe")
        self.assertEqual(message.status, "error")


class BuscarPedidosTest(unittest.TestCase):
    def test_returns_count_total_and_orders_oldest_first(self):
        orders = json.loads(buscar_pedidos.invoke({"cuenta": "CTA-8K2M"}))
        self.assertEqual(orders["cantidad"], 3)
        self.assertEqual(orders["total"], 126250.0)
        self.assertEqual(orders["moneda"], "ARS")
        self.assertEqual([o["id"] for o in orders["pedidos"]], ["P-5001", "P-5017", "P-5042"])
        self.assertNotIn("cuenta", orders["pedidos"][0])

    def test_accepts_account_in_lowercase_with_spaces(self):
        orders = json.loads(buscar_pedidos.invoke({"cuenta": " cta-8k2m "}))
        self.assertEqual(orders["cuenta"], "CTA-8K2M")

    def test_account_without_orders_is_zero_not_error(self):
        orders = json.loads(buscar_pedidos.invoke({"cuenta": "CTA-0D5R"}))
        self.assertEqual((orders["cantidad"], orders["total"], orders["pedidos"]), (0, 0, []))

    def test_customer_number_instead_of_account_points_to_buscar_cliente(self):
        message = tool_message(buscar_pedidos, cuenta="102")
        self.assertEqual(message.status, "error")
        self.assertIn("buscar_cliente", message.text)

    def test_unknown_account_is_an_error(self):
        message = tool_message(buscar_pedidos, cuenta="CTA-ZZZZ")
        self.assertEqual(message.status, "error")
        self.assertIn("no existe", message.text)


class ToolDescriptionTest(unittest.TestCase):
    def test_model_sees_how_to_chain_the_tools_and_handle_errors(self):
        self.assertEqual([tool.name for tool in TOOLS], ["buscar_cliente", "buscar_pedidos"])
        for tool in TOOLS:
            with self.subTest(tool=tool.name):
                self.assertIn("CTA-XXXX", tool.description)
                self.assertIn("Errores", tool.description)
                self.assertTrue(tool.handle_tool_error)


if __name__ == "__main__":
    unittest.main()
