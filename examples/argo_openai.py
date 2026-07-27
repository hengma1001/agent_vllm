"""Same classification, but against a remote OpenAI-compatible endpoint (ANL Argo).

Only the ``base_url`` and ``api_key`` change -- the client code is identical to
the local-server example. The Argo "api key" is your ANL username; set it via
``ARGO_API_KEY`` rather than hard-coding it.
"""

import os

from llm_agent import ServerConfig, get_client

config = ServerConfig(
    model="gpto4mini",
    base_url="https://apps.inside.anl.gov/argoapi/v1",
    api_key=os.environ.get("ARGO_API_KEY", "heng.ma"),
)
client = get_client(config)

completion = client.chat.completions.create(
    model=config.model,
    messages=[{"role": "user", "content": "Classify this sentiment: vLLM is wonderful!"}],
    extra_body={"guided_choice": ["positive", "negative"]},
)
print(completion.choices[0].message.content)
