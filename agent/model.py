"""
Model configuration: shared by the main agent assembly (core.py) and the sub agent module
(subagents.py), so neither has to import the other.
"""
import os

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider

# Read the API key from the environment
API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    raise RuntimeError("Set the API_KEY environment variable first")

MODEL_NAME = "deepseek-v4-flash"

model = OpenAIChatModel(
    MODEL_NAME,
    provider=DeepSeekProvider(api_key=API_KEY),
)
