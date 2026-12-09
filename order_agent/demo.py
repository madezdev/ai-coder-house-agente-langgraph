"""Demo: the question of the assignment, then a follow-up in the same thread, traced to trazas/.

    python -m order_agent.demo [--hilo demo-102]

Each turn opens the SQLite checkpointer again, so the follow-up only knows the first
question if the memory was read back from disk.
"""

import argparse
import asyncio
import logging
import re
from datetime import datetime

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from order_agent.graph import CONTEXT_MAX_TOKENS, RECURSION_LIMIT, build_graph
from order_agent.runner import Turn, config_for, run_turn
from order_agent.settings import TRACES_DIR, chat_model_for, configure_logging, settings_from_env
from order_agent.trace import format_step, write_trace

QUESTIONS = (
    "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?",
    "¿y el último?",
)
THREAD_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

logger = logging.getLogger("order_agent.demo")


def thread_id_arg(value: str) -> str:
    if not THREAD_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("usa letras, números, guiones o guiones bajos")
    return value


async def run_demo(thread_id: str) -> None:
    settings = settings_from_env()
    llm = chat_model_for(settings)
    started = datetime.now().isoformat(timespec="seconds")
    turns: list[Turn] = []
    for question in QUESTIONS:
        async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
            graph = build_graph(llm, checkpointer=saver)
            logger.info("\nPregunta (hilo %s): %s", thread_id, question)
            turn = await run_turn(
                graph, question, thread_id, on_step=lambda step: logger.info(format_step(step))
            )
            turns.append(turn)
            stored = await graph.aget_state(config_for(thread_id))
        meta = {
            "fecha": started,
            "hilo": thread_id,
            "modelo": settings.model,
            "recursion_limit": RECURSION_LIMIT,
            "contexto_max_tokens": CONTEXT_MAX_TOKENS,
            "checkpointer": f"AsyncSqliteSaver ({settings.checkpoint_db.name})",
            "mensajes_en_el_hilo": len(stored.values["messages"]),
        }
        # Written after every turn, so a failure in the follow-up keeps the first one.
        json_path, log_path = write_trace(TRACES_DIR, thread_id, meta, turns)
    logger.info("\nTraza: %s y %s", json_path, log_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--hilo",
        type=thread_id_arg,
        default=f"demo-{datetime.now():%Y%m%d-%H%M%S}",
        help="thread_id de la conversación; también nombra los archivos de la traza",
    )
    configure_logging()
    asyncio.run(run_demo(parser.parse_args().hilo))


if __name__ == "__main__":
    main()
