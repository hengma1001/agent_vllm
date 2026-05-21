from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel


# 1. Define your strict data schema
class UserProfile(BaseModel):
    name: str
    age: int
    occupation: str


# 2. Connect to your local vLLM instance (running on port 8000)
# This maps as a drop-in OpenAI-compatible replacement
model = OpenAIModel(
    model_name="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",  # vLLM doesn't usually need a key for local hosting
)

# 3. Create the agent
agent = Agent(model, result_type=UserProfile)

# 4. Run the query
result = agent.run_sync("Extract John Doe's information. He is 30 years old and a Software Engineer.")
print(result.data)
