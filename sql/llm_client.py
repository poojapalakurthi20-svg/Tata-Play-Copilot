
import os
import time
import requests

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

MOCK_URL = mock_llm.URL
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Calls the mock LLM by default.
    Live mode can be enabled using LLM_MODE=live.
    Retries HTTP 429 only, up to 3 retries.
    """

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        url = LIVE_URL
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    else:
        url = MOCK_URL
        headers = {
            "Authorization": "Bearer mock-key",
            "Content-Type": "application/json",
        }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        if mode == "mock":
            response = mock_llm.post(
                url,
                headers=headers,
                json=payload,
            )
        else:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=60,
            )

        if response.status_code == 429:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                print(f"Rate limited. Retry {attempt + 1} after {delay}s")
                time.sleep(delay)
                continue

            response.raise_for_status()

        if response.status_code in (400, 401, 404):
            response.raise_for_status()

        response.raise_for_status()

        data = response.json()

        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")

        if finish_reason == "length":
            print("Warning: LLM response was truncated (finish_reason=length).")

        return choice["message"]["content"]

    raise RuntimeError("LLM call failed after retries.")
