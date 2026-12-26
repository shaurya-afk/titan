"""OpenAI-compatible LLM factory and LangSmith tracing helpers."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from titan.tools.filesystem.summarizer import LLM

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"


def load_environment() -> None:
    """Load environment variables from .env without printing or reading secrets into code."""
    load_dotenv(override=False)


def configure_langsmith() -> dict[str, Any]:
    """Ensure LangSmith tracing settings from environment are normalized.

    Returns non-secret metadata describing whether tracing is enabled.
    """
    load_environment()

    tracing_flag = (
        os.getenv("LANGSMITH_TRACING")
        or os.getenv("LANGCHAIN_TRACING_V2")
        or ""
    ).strip().lower()
    api_key_present = bool(
        os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    )
    enabled = tracing_flag in ("true", "1", "yes") and api_key_present
    project = (
        os.getenv("LANGSMITH_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT")
        or "titan"
    )

    if enabled:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", project)

    return {
        "enabled": enabled,
        "project": project,
    }


def build_chat_model(
    model: str | None = None,
    *,
    temperature: float = 0.0,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
    max_retries: int = 2,
    **kwargs: Any,
) -> ChatOpenAI:
    """Construct an OpenAI-compatible ChatOpenAI client from env vars or explicit overrides."""
    load_environment()

    resolved_model = (
        model
        or os.getenv("OPENAI_MODEL")
        or os.getenv("MODEL_NAME")
        or DEFAULT_MODEL
    )
    resolved_base_url = (
        base_url
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or None
    )
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY") or None

    init_kwargs: dict[str, Any] = {
        "model": resolved_model,
        "temperature": temperature,
        "timeout": timeout,
        "max_retries": max_retries,
        **kwargs,
    }
    if resolved_base_url:
        init_kwargs["base_url"] = resolved_base_url
    if resolved_api_key:
        init_kwargs["api_key"] = resolved_api_key

    return ChatOpenAI(**init_kwargs)


def as_text_llm(chat_model: BaseChatModel) -> LLM:
    """Adapt a LangChain chat model to the simple async text LLM callable."""

    async def call_model(prompt: str) -> str:
        response = await chat_model.ainvoke(prompt)
        content = response.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            ]
            return "".join(parts)
        return str(content)

    return call_model


def build_run_config(
    thread_id: str,
    task_id: str,
    project_root: str | Path,
    *,
    run_name: str = "titan-agent",
    tags: list[str] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> RunnableConfig:
    """Build RunnableConfig carrying checkpointer thread_id and safe LangSmith metadata."""
    project_name = Path(project_root).name
    metadata: dict[str, Any] = {
        "task_id": task_id,
        "project": project_name,
        **(extra_metadata or {}),
    }
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": run_name,
        "tags": list(tags or ["titan", "single-agent"]),
        "metadata": metadata,
    }
