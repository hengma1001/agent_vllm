"""Configuration models for the LLM backends."""

from __future__ import annotations

from typing import Any, Dict

from pydantic import Field

from .utils import BaseModel


class ServerConfig(BaseModel):
    """Connection settings for an OpenAI-compatible server.

    Works for a local vLLM server (``vllm serve ...``) as well as any remote
    endpoint that speaks the OpenAI API (e.g. ANL Argo).
    """

    model: str
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"


class OfflineConfig(BaseModel):
    """Settings for an in-process (offline) vLLM engine."""

    model: str
    engine_kwargs: Dict[str, Any] = Field(default_factory=dict)
