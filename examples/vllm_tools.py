from pydantic_ai import Agent, RunContext, WebSearchTool
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.models.outlines import OutlinesModel
from vllm import LLM


async def prepared_web_search(ctx: RunContext[dict]) -> WebSearchTool | None:
    if not ctx.deps.get("location"):
        return None

    return WebSearchTool(
        user_location={"city": ctx.deps["location"]},
    )


model = OutlinesModel.from_vllm_offline(LLM("Qwen/Qwen3-8B"))

agent = Agent(
    model,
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
