"""Tools of the agent over the simulated database.

A failed lookup raises ToolException; with handle_tool_error the tool hands its message back
to the model as an observation, so the model can retry with a fixed argument or ask the user.
"""

import json
import re
import unicodedata

from langchain_core.tools import BaseTool, ToolException, tool

from order_agent.data import CUSTOMERS, ORDERS

ACCOUNT_PATTERN = re.compile(r"^CTA-[A-Z0-9]{4}$")


def _fold(text: str) -> str:
    """Lowercase without accents, so 'diaz' finds 'Díaz'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char)).casefold()


def _to_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


def _customer_by_id(customer_id: int) -> dict:
    if customer_id <= 0:
        raise ToolException(f"Error: cliente_id={customer_id} no es válido; es un entero positivo.")
    for customer in CUSTOMERS:
        if customer["id"] == customer_id:
            return customer
    raise ToolException(
        f"Error: no existe el cliente {customer_id}. No inventes datos: pedile al usuario que "
        "confirme el número o que te dé el nombre del cliente."
    )


def _quote(text: str, limit: int = 40) -> str:
    """The argument as the error repeats it, cut so a huge one does not flood the context."""
    return repr(text if len(text) <= limit else text[:limit] + "…")


def _customer_by_name(name: str, wanted: str) -> dict:
    matches = [customer for customer in CUSTOMERS if wanted in _fold(customer["nombre"])]
    if not matches:
        raise ToolException(
            f"Error: ningún cliente se llama {_quote(name)}. Pedile al usuario el número "
            "de cliente."
        )
    if len(matches) > 1:
        candidates = "; ".join(f"{c['id']} {c['nombre']} ({c['ciudad']})" for c in matches)
        raise ToolException(
            f"Error: {_quote(name)} es ambiguo, coincide con {len(matches)} clientes: "
            f"{candidates}. Pedile al usuario que aclare cuál es."
        )
    return matches[0]


@tool
def buscar_cliente(cliente_id: int | None = None, nombre: str | None = None) -> str:
    """Busca un cliente de la tienda por su número o por su nombre y devuelve su ficha.

    Llamala siempre antes de buscar_pedidos: la ficha trae la cuenta del cliente
    (formato CTA-XXXX), el único dato con el que se consultan sus pedidos. El número
    de cliente (por ejemplo 102) no sirve para buscar pedidos.

    Args:
        cliente_id: número de cliente, un entero positivo (por ejemplo 102). Si el
            usuario lo dio, usalo antes que el nombre.
        nombre: nombre, apellido o parte del nombre completo. No distingue mayúsculas
            ni tildes.

    Returns:
        JSON con id, nombre, ciudad y cuenta del cliente.

    Errores (el texto empieza con "Error:" y dice qué hacer):
        - Dato incompleto: no se pasó ni cliente_id ni nombre. Pedile al usuario uno de los dos.
        - El cliente no existe. No inventes datos: pedile al usuario que confirme el número.
        - El nombre es ambiguo: el error lista los candidatos para que el usuario elija uno.
    """
    if cliente_id is not None:
        return _to_json(_customer_by_id(cliente_id))
    # Spaces collapsed and accents dropped: a name of lone accent marks folds to nothing.
    wanted = _fold(" ".join((nombre or "").split()))
    if wanted:
        return _to_json(_customer_by_name(nombre, wanted))
    raise ToolException(
        "Error: dato incompleto, falta cliente_id o nombre. Pedile al usuario el número de "
        "cliente o su nombre."
    )


@tool
def buscar_pedidos(cuenta: str) -> str:
    """Devuelve los pedidos de una cuenta de cliente con la cantidad y el total gastado.

    Necesita la cuenta que devuelve buscar_cliente: si solo tenés el número o el nombre
    del cliente, llamá primero a buscar_cliente.

    Args:
        cuenta: código de cuenta con formato CTA-XXXX (cuatro letras o números), tal
            como figura en la ficha del cliente. No acepta el número de cliente ni el nombre.

    Returns:
        JSON con la cuenta, la cantidad de pedidos, el total (en pesos argentinos, ARS)
        y la lista de pedidos ordenada del más antiguo al más reciente, cada uno con id,
        fecha (AAAA-MM-DD), total y estado. El último de la lista es el más reciente.
        Una cuenta sin pedidos devuelve cantidad 0, no un error.

    Errores (el texto empieza con "Error:" y dice qué hacer):
        - La cuenta no tiene el formato CTA-XXXX (por ejemplo, se pasó "102"): buscá
          primero al cliente con buscar_cliente y usá su cuenta.
        - La cuenta no existe: volvé a buscar al cliente. No inventes una cuenta.
    """
    account = cuenta.strip().upper()
    if not ACCOUNT_PATTERN.fullmatch(account):
        raise ToolException(
            f"Error: {_quote(cuenta)} no es una cuenta; el formato es CTA-XXXX. Si tenés el "
            "número o el nombre del cliente, buscá primero su cuenta con buscar_cliente."
        )
    if all(customer["cuenta"] != account for customer in CUSTOMERS):
        raise ToolException(
            f"Error: la cuenta {account} no existe. Volvé a buscar al cliente con buscar_cliente."
        )
    orders = sorted((o for o in ORDERS if o["cuenta"] == account), key=lambda o: o["fecha"])
    return _to_json(
        {
            "cuenta": account,
            "cantidad": len(orders),
            "total": round(sum(order["total"] for order in orders), 2),
            "moneda": "ARS",
            "pedidos": [{k: v for k, v in order.items() if k != "cuenta"} for order in orders],
        }
    )


TOOLS: tuple[BaseTool, ...] = (buscar_cliente, buscar_pedidos)
for _tool in TOOLS:
    _tool.handle_tool_error = True
