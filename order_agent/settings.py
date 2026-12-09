"""Settings of the agent: .env keys, chat model and checkpoint database."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
TRACES_DIR = ROOT / "trazas"

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_CHECKPOINT_DB = "checkpoints.sqlite"
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Settings:
    # repr=False keeps the key out of logs, tracebacks and test diffs.
    openai_api_key: str = field(repr=False)
    model: str
    reasoning_effort: str | None
    checkpoint_db: Path


def settings_from_env(path: Path = ENV_PATH) -> Settings:
    if not path.is_file():
        raise ValueError(f"Falta {path.name}; copia .env.example y completa OPENAI_API_KEY")
    values = dotenv_values(path)
    api_key = (values.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Falta OPENAI_API_KEY en .env")
    effort = (values.get("LLM_REASONING_EFFORT") or "").strip().lower() or None
    if effort and effort not in REASONING_EFFORTS:
        raise ValueError(
            f"LLM_REASONING_EFFORT={effort!r} no es válido: usa {', '.join(REASONING_EFFORTS)}"
        )
    checkpoint_db = Path((values.get("CHECKPOINT_DB") or "").strip() or DEFAULT_CHECKPOINT_DB)
    return Settings(
        openai_api_key=api_key,
        model=(values.get("LLM_MODEL") or "").strip() or DEFAULT_MODEL,
        reasoning_effort=effort,
        checkpoint_db=checkpoint_db if checkpoint_db.is_absolute() else ROOT / checkpoint_db,
    )


def chat_model_for(settings: Settings) -> ChatOpenAI:
    """temperature=0 keeps the tool choice stable; reasoning models take an effort instead."""
    options = (
        {"reasoning_effort": settings.reasoning_effort}
        if settings.reasoning_effort
        else {"temperature": 0}
    )
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.openai_api_key,
        timeout=60,
        max_retries=2,
        **options,
    )


def configure_logging() -> None:
    """Shows the agent steps; the SDKs log every HTTP call at INFO and would bury them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for sdk in ("httpx", "openai"):
        logging.getLogger(sdk).setLevel(logging.WARNING)
