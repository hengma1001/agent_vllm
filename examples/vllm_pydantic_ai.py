"""Extract typed data with pydantic-ai over a served vLLM model.

Start the server first, e.g. ``vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000``.
"""

from pydantic import BaseModel
from pydantic_ai import Agent

from llm_agent import ServerConfig, get_served_model


# 1. Define your strict data schema
class UserProfile(BaseModel):
    name: str
    age: int
    occupation: str


# 2. Point a pydantic-ai model at the local vLLM server (drop-in OpenAI replacement)
config = ServerConfig(model="Qwen/Qwen2.5-7B-Instruct")
agent = Agent(get_served_model(config), result_type=UserProfile)

# 3. Run the query
result = agent.run_sync("Extract John Doe's information. He is 30 years old and a Software Engineer.")
print(result.data)
