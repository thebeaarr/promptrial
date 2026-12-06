"""Each candidate receives its own system prompt and the shared task."""

import os

from .llm import call_llm

AGENT_MODEL = os.getenv("AGENT_MODEL", "openai/gpt-oss-20b")


def run_agent(prompt: str, task: str) -> str:
    return call_llm(system_prompt=prompt, user_message=task, model=AGENT_MODEL)
