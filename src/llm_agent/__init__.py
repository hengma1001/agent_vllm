"""llm_agent: run LLM agents and structured outputs on vLLM.

Supports three backends behind a small, uniform API:

* a local vLLM OpenAI-compatible server,
* any remote OpenAI-compatible endpoint,
* an in-process (offline) vLLM engine.
"""

from __future__ import annotations

from .api import get_client, get_offline_model, get_served_model
from .config import OfflineConfig, ServerConfig

__version__ = "0.0.2"

__all__ = [
    "ServerConfig",
    "OfflineConfig",
    "get_client",
    "get_served_model",
    "get_offline_model",
]
