"""
agents.py - Agent A and Agent B.

An agent here is simply: ONE LLM call.
  system prompt = the user's Prompt A (or Prompt B)
  user message  = the task
Each agent gets ONLY its own prompt. It never sees the other prompt or output.
That is what "isolation" means in the subject.
"""


import os
from .llm import call_llm

AGENT_MODEL = os.getenv("AGENT_MODEL" , "openai/gpt-oss-20b")


def run_agent(prompt: str , task : str ) -> str : 
    return call_llm(system_prompt=prompt, user_message=task , model=AGENT_MODEL)
