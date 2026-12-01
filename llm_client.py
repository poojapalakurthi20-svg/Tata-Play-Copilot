
import os
import time
import requests

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

MOCK_URL = mock_llm.URL
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        url = LIVE_URL
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    else:
        mode = "mock"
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
                print(f"429 rate limit. Retrying in {delay} seconds")
                time.sleep(delay)
                continue

            raise RuntimeError("Rate limit exceeded after retries")

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with status {response.status_code}: "
                f"{response.text}"
            )

        if response.status_code != 200:
            raise RuntimeError(
                f"LLM request failed with status {response.status_code}: "
                f"{response.text}"
            )

        data = response.json()
        choice = data["choices"][0]

        if choice.get("finish_reason") == "length":
            print("Warning: response truncated due to token limit")

        return choice["message"]["content"]

    raise RuntimeError("LLM call failed")
