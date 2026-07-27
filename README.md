# agent_vllm

Minimal, runnable examples for driving LLM **agents** and **structured outputs** against
[vLLM](https://github.com/vllm-project/vllm) — served locally, run fully offline, or reached
through a remote OpenAI-compatible endpoint. Ships with an Apptainer/Singularity container
definition so the whole stack (CUDA + vLLM + pydantic-ai) is reproducible on GPU clusters.

## What's here

The reusable logic lives in the `llm_agent` package; the `examples/` scripts are thin
consumers of it.

| Path | What it shows |
| --- | --- |
| `src/llm_agent/config.py` | `ServerConfig` (OpenAI-compatible: local vLLM or remote) and `OfflineConfig` (in-process vLLM). |
| `src/llm_agent/api.py` | Factories: `get_client`, `get_served_model`, `get_offline_model` (heavy deps imported lazily). |
| `src/llm_agent/utils.py` | Logging + a YAML-serializable `BaseModel` the config classes build on. |
| `examples/vllm_pydantic.py` | Constrained generation against a local vLLM server via the OpenAI client (`guided_choice`). |
| `examples/vllm_pydantic_ai.py` | Extracting typed data into a Pydantic model with `pydantic-ai` over an OpenAI-compatible vLLM server. |
| `examples/vllm_tools.py` | An offline (`vllm.LLM`) `pydantic-ai` agent with a conditionally-enabled native web-search tool. |
| `examples/argo_openai.py` | Same client pointed at a remote endpoint (ANL Argo) instead of a local server. |
| `tests/` | Unit tests for the config models and client factory. |
| `container/agent_vllm.def` | Apptainer/Singularity recipe: CUDA 12.9 + Miniforge + `vllm`, `pydantic-ai-slim`, `openai`. |
| `requirements.txt` | Pinned PyTorch / vLLM versions for a working install. |

## Two ways to run

The examples cover the two main integration styles.

**1. Served (OpenAI-compatible).** Start a vLLM server and talk to it with the standard OpenAI
client or `pydantic-ai`. This is what `vllm_pydantic.py` and `vllm_pydantic_ai.py` use.

```bash
vllm serve Qwen/Qwen3-8B --port 8000
```

```python
from llm_agent import ServerConfig, get_client

config = ServerConfig(model="Qwen/Qwen3-8B")  # base_url defaults to localhost:8000/v1
client = get_client(config)

completion = client.chat.completions.create(
    model=config.model,
    messages=[{"role": "user", "content": "Classify this sentiment: vLLM is wonderful!"}],
    extra_body={"guided_choice": ["positive", "negative"]},
)
print(completion.choices[0].message.content)
```

Override `base_url`/`api_key` on `ServerConfig` to point at any OpenAI-compatible service — see
`examples/argo_openai.py`.

**2. Offline (in-process).** Build a model from an in-process `vllm.LLM` with `get_offline_model`
and run an agent without a server — see `examples/vllm_tools.py`.

## Installation

```bash
pip install -r requirements.txt   # pinned torch/vllm (see note below)
pip install -e .                   # llm_agent + openai, pydantic, pydantic-ai-slim, pyyaml
```

`requirements.txt` pins the PyTorch ecosystem (`torch==2.6.0`, …) and `vllm==0.20.1` against the
CUDA 12.4 wheel index; adjust the pins to match your CUDA toolkit. Installing the package with the
`vllm` extra (`pip install -e '.[vllm]'`) pulls vLLM unpinned instead.

## Container

Build the reproducible GPU image with Apptainer (or Singularity):

```bash
apptainer build agent_vllm.sif container/agent_vllm.def
apptainer run --nv agent_vllm.sif python examples/vllm_pydantic.py
```

The definition starts from `nvidia/cuda:12.9.2-cudnn-devel-ubuntu22.04`, installs Miniforge with
Python 3.12, and pulls in `vllm`, `pydantic-ai-slim`, and `openai`.

## Requirements

- An NVIDIA GPU with a matching CUDA toolkit (examples target Qwen models).
- Python ≥ 3.10.

## License

MIT — see [LICENSE](LICENSE).
