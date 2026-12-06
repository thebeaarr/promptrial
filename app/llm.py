"""HTTP transport for Groq and local Ollama, plus offline demo fixtures."""

import hashlib
import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
AGENT_TEMPERATURE = 0.7
JUDGE_TEMPERATURE = 0


class LLMError(Exception):
    """A provider request failed or returned no usable answer."""


class InvalidResponseError(LLMError):
    """The provider returned no usable completion."""


class RateLimitError(LLMError):
    """A provider rate limit or quota was reached."""


def provider() -> str:
    if os.getenv("OLLAMA_BASE_URL"):
        return "Ollama"
    return "Groq" if os.getenv("GROQ_API_KEY", "").strip() else "Mock"


def is_mock() -> bool:
    return provider() == "Mock"


def call_llm(system_prompt: str, user_message: str, model: str,
             temperature: float = AGENT_TEMPERATURE, *, mock_judge_scores: dict | None = None,
             response_schema: dict | None = None) -> str:
    """Send one isolated system/user message pair and return visible answer text."""
    if is_mock():
        return _mock_answer(user_message, system_prompt, mock_judge_scores)

    local_url = os.getenv("OLLAMA_BASE_URL")
    url = f"{local_url.rstrip('/')}/v1/chat/completions" if local_url else GROQ_URL
    headers = {} if local_url else {
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY'].strip()}"
    }
    body = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    }
    if response_schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "scorecard", "schema": response_schema, "strict": True},
        }
    try:
        timeout = httpx.Timeout(180 if local_url else 90, connect=10)
        response = httpx.post(url, headers=headers, json=body, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise LLMError("Model request timed out. Try again or use shorter inputs.") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Could not reach {provider()}. Check the connection and configuration.") from exc

    if response.status_code == 429:
        retry = response.headers.get("Retry-After")
        hint = f" Retry-After: {retry}." if retry else " Try again later."
        raise RateLimitError(f"{provider()} rate limit or quota reached (HTTP 429).{hint}")
    if response.status_code in (401, 403):
        raise LLMError(f"{provider()} denied access (HTTP {response.status_code}). Check credentials.")
    if response.status_code == 402:
        raise RateLimitError(f"{provider()} quota or billing limit reached (HTTP 402).")
    if not response.is_success:
        raise LLMError(f"{provider()} returned HTTP {response.status_code}. Check model availability and input size.")

    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise InvalidResponseError(f"{provider()} returned a malformed completion.") from exc
    if not isinstance(content, str) or not content.strip():
        raise InvalidResponseError(f"{provider()} returned an empty answer.")
    try:
        content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidResponseError(f"{provider()} returned invalid Unicode.") from exc
    return content


def _mock_answer(user_message: str, system_prompt: str, scores: dict | None) -> str:
    """Return labelled fixtures for UI and failure-path testing."""
    time.sleep(0.45 if scores is not None else 0.7)
    if scores is not None:
        if "[badjudge]" in json.loads(user_message)["task"]:
            return "This deliberately malformed mock response exercises validation."
        return json.dumps({
            "scores": {"A": scores, "B": scores},
            "verdict": "Mock fixture: both outputs receive fixed scores for UI testing.",
            "winner": "tie",
        })
    if "[ratelimit]" in system_prompt:
        raise RateLimitError("Simulated rate limit or quota reached (HTTP 429).")
    if "[fail]" in system_prompt:
        raise LLMError("Simulated provider failure.")
    if "[empty]" in system_prompt:
        raise LLMError("Simulated empty answer.")
    fixture = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:8]
    return f"[MOCK OUTPUT {fixture}]\nSimulated answer to: {user_message}"
