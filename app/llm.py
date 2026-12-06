"""
llm.py - the ONLY file that talks to the LLM provider.

An "LLM API call" is just an HTTP POST request:
  - we send a JSON body with a list of messages (system + user)
  - the provider answers with JSON containing the model's text

We use Groq because it has a free tier and an OpenAI-compatible API.
If no GROQ_API_KEY is set, we run in MOCK mode (fake answers, no network),
so the demo always works, even without internet or key.
"""


import json 
import os
import random
import time


import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(Exception):
    """Any failure while calling the model (network ,bad key ,server error , etc ...)"""

class RateLimitError(LLMError):
    """HTTP 429: we sent too many requests or used our free quota."""


def is_mock() -> bool:
    return not os.getenv("GROQ_API_KEY") # if no key, we run in MOCK mode

def call_llm(system_prompt:str , user_message: str ,model : str , temperature : float = 0.7) -> str:
    """Send ONE chat request and return model's text answer """
    if is_mock():
        return _mock_answer(system_prompt , user_message)


    headers = {
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}

    body = {
        "model": model,
        "temperature": temperature,
        "messages": [
            # system = the "rules / personality"  of the model 
            {"role" : "system" , "content" : system_prompt},
            # user = the actual request
            {"role": "user" , "content" : user_message}
        ],
    }
    try:
        r = httpx.post(GROQ_URL , headers=headers , json=body , timeout=60)
    except httpx.HTTPError as e : 
        raise LLMError(f"Network error while calling LLM: {e}") from e

    if r.status_code == 429:
        wait = r.headers.get("Retry-After" , "1")
        raise RateLimitError(f"Rate limit exceeded. Retry after {wait} seconds.")
    if r.status_code != 200:
        raise LLMError(f"LLM API returned status {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"]



# -------------------------------------------
def _mock_answer(system_prompt:str , user_message : str) -> str : 
    """Fake model , Put [fail] or [ratelimit] in prompt to test error handling"""
    time.sleep(random.uniform(0.5 , 1.5)) # pretend to think for a bit 
    if "[ratelimit]" in system_prompt:
        raise RateLimitError("Rate limit / quota reached (HTTP 429). Retry after 30s. (mock)")
    if "[fail]" in system_prompt:
        raise LLMError("Simulated provider failure (mock).")


    if "You are an impartial judge" in system_prompt:
        if "[badjudge]" in system_prompt:
            return "Sorry, I think both are nice!" # malformed on purpose
        s = lambda: random.randint(4 , 10)
        a = {"accuracy" : s() , "quality" : s() , "efficiency" : s() }
        b = {"accuracy" : s() , "quality" : s() , "efficiency" : s() }

        ta  , tb = sum(a.values()) , sum(b.values())

        winner = "A" if ta > tb else "B" if tb > ta else "Tie"
        return ('{"reasoning" : "Mock reasoning compared both outputs to the task",' 
                f'"scores": {{"A": {json.dumps(a)} , "B": {json.dumps(b)}}},'
                '"verdict": "Mock verdict: one output followed the task more closely.",'
                f'"winner": "{winner}"}}')
    return (f"[MOCK ANSWER]\nI followed my instructions: \"{system_prompt[:60]}...\"\n"
            f"Task was: \"{user_message[:80]}\"\nHere is a made-up answer.")
    