"""Factories for OpenAI clients and pydantic-ai models backed by vLLM.

Heavy dependencies (``openai``, ``pydantic_ai``, ``vllm``) are imported lazily
inside each function so that ``import llm_agent`` stays cheap and the
server-only paths do not require ``vllm`` to be installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import OfflineConfig, ServerConfig

if TYPE_CHECKING:
    from openai import OpenAI


def get_client(config: ServerConfig) -> "OpenAI":
    """Return an OpenAI client pointed at an OpenAI-compatible server."""
    from openai import OpenAI

    return OpenAI(base_url=config.base_url, api_key=config.api_key)


def get_served_model(config: ServerConfig):
    """Return a pydantic-ai model backed by an OpenAI-compatible server."""
    from pydantic_ai.models.openai import OpenAIModel

    return OpenAIModel(
        model_name=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
    )


def get_offline_model(config: OfflineConfig):
    """Return a pydantic-ai model backed by an in-process vLLM engine."""
    from pydantic_ai.models.outlines import OutlinesModel
    from vllm import LLM

    return OutlinesModel.from_vllm_offline(LLM(config.model, **config.engine_kwargs))
