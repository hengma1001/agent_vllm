"""Offline pydantic-ai agent (in-process vLLM) with a conditional web-search tool.

No server required -- the model is loaded directly with ``vllm.LLM``.
"""

from pydantic_ai import Agent, RunContext, WebSearchTool
from pydantic_ai.capabilities import NativeTool

from llm_agent import OfflineConfig, get_offline_model


async def prepared_web_search(ctx: RunContext[dict]) -> WebSearchTool | None:
    if not ctx.deps.get("location"):
        return None

    return WebSearchTool(
        user_location={"city": ctx.deps["location"]},
    )


config = OfflineConfig(model="Qwen/Qwen3-8B")

agent = Agent(
    get_offline_model(config),
    capabilities=[NativeTool(prepared_web_search)],
    deps_type=dict,
)

# Run with location
result = agent.run_sync(
    "What is the weather like?",
    deps={"location": "London"},
)
print(result.output)
# > It's currently raining in London.

# Run without location (tool will be omitted)
result = agent.run_sync(
    "What is the capital of France?",
    deps={"location": None},
)
print(result.output)
# > The capital of France is Paris.
