"""Writes the ReAct trace of a demo run as JSON (for tools) and as a log (for people)."""

import json
from dataclasses import asdict
from pathlib import Path

from order_agent.runner import ACTION, OBSERVATION, Turn


def _arguments(args: dict) -> str:
    return json.dumps(args, ensure_ascii=False)


def format_step(step: dict) -> str:
    number = f"{step['paso']:>2}."
    if step["tipo"] == ACTION:
        lines = []
        if step["razonamiento"]:
            lines.append(f"{number} Razonamiento: {step['razonamiento']}")
        for call in step["llamadas"]:
            prefix = "    " if lines else number
            lines.append(f"{prefix} Acción: {call['herramienta']}({_arguments(call['args'])})")
        return "\n".join(lines)
    if step["tipo"] == OBSERVATION:
        label = "Observación con error" if step["error"] else "Observación"
        return f"{number} {label} [{step['herramienta']}]: {step['resultado']}"
    return f"{number} Respuesta: {step['texto']}"


def format_turn(turn: Turn, number: int) -> str:
    lines = [f"--- Turno {number} · hilo {turn.thread_id}", f"Pregunta: {turn.question}"]
    lines += [format_step(step) for step in turn.steps]
    if turn.stopped_by_limit:
        lines.append(f"Ciclo cortado por recursion_limit. Respuesta: {turn.answer}")
    lines.append(f"({turn.tool_calls} llamadas a herramientas, {turn.seconds} s)")
    return "\n".join(lines)


def format_log(meta: dict, turns: list[Turn]) -> str:
    header = [f"{key}: {value}" for key, value in meta.items()]
    body = [format_turn(turn, number) for number, turn in enumerate(turns, start=1)]
    return "\n".join(header) + "\n\n" + "\n\n".join(body) + "\n"


def write_trace(directory: Path, name: str, meta: dict, turns: list[Turn]) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{name}.json"
    log_path = directory / f"{name}.log"
    payload = {**meta, "turnos": [asdict(turn) for turn in turns]}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_path.write_text(format_log(meta, turns), encoding="utf-8")
    return json_path, log_path
