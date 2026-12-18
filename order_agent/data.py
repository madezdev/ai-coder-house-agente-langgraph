"""Simulated store database: customers and their orders, kept in memory.

Orders are filed under the customer's account (CTA-XXXX), not under the customer number,
so answering about a customer's orders takes two lookups.
"""

CUSTOMERS = (
    {"id": 101, "nombre": "Ana Pereyra", "ciudad": "Córdoba", "cuenta": "CTA-4F7Q"},
    {"id": 102, "nombre": "Bruno Díaz", "ciudad": "Rosario", "cuenta": "CTA-8K2M"},
    {"id": 103, "nombre": "Carla Gómez", "ciudad": "Mendoza", "cuenta": "CTA-1Z9X"},
    {"id": 104, "nombre": "Bruno Fernández", "ciudad": "Buenos Aires", "cuenta": "CTA-6H3T"},
    {"id": 105, "nombre": "Diego Ruiz", "ciudad": "Salta", "cuenta": "CTA-0D5R"},
)


def _order(order_id: str, account: str, date: str, total: float, status: str) -> dict:
    return {"id": order_id, "cuenta": account, "fecha": date, "total": total, "estado": status}


ORDERS = (
    _order("P-5001", "CTA-8K2M", "2026-09-14", 45200.0, "entregado"),
    _order("P-5003", "CTA-4F7Q", "2026-09-20", 12900.0, "entregado"),
    _order("P-5017", "CTA-8K2M", "2026-10-03", 18750.0, "entregado"),
    _order("P-5021", "CTA-6H3T", "2026-10-11", 99990.0, "entregado"),
    _order("P-5030", "CTA-1Z9X", "2026-10-28", 31400.0, "entregado"),
    _order("P-5042", "CTA-8K2M", "2026-11-21", 62300.0, "en camino"),
    _order("P-5048", "CTA-4F7Q", "2026-11-30", 8600.0, "preparando"),
)
