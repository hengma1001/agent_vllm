"""Constrained classification against a local vLLM OpenAI-compatible server.

Start the server first, e.g. ``vllm serve Qwen/Qwen3-8B --port 8000``.
"""

from llm_agent import ServerConfig, get_client

config = ServerConfig(model="Qwen/Qwen3-8B")
client = get_client(config)

completion = client.chat.completions.create(
    model=config.model,
    messages=[{"role": "user", "content": "Classify this sentiment: vLLM is wonderful!"}],
    extra_body={"guided_choice": ["positive", "negative"]},
)
print(completion.choices[0].message.content)
