"""Tests for the config models and the OpenAI client factory."""

from __future__ import annotations

from llm_agent import OfflineConfig, ServerConfig, get_client


def test_server_config_defaults():
    cfg = ServerConfig(model="Qwen/Qwen3-8B")
    assert cfg.base_url == "http://localhost:8000/v1"
    assert cfg.api_key == "EMPTY"


def test_get_client_uses_config():
    cfg = ServerConfig(model="m", base_url="http://localhost:1234/v1", api_key="k")
    client = get_client(cfg)
    assert str(client.base_url).rstrip("/") == "http://localhost:1234/v1"
    assert client.api_key == "k"


def test_offline_config_yaml_roundtrip(tmp_path):
    cfg = OfflineConfig(model="Qwen/Qwen3-8B", engine_kwargs={"max_model_len": 2048})
    path = tmp_path / "cfg.yaml"
    cfg.dump_yaml(path)
    assert OfflineConfig.from_yaml(path) == cfg
