import json
import os
import re
import time

THINKING_DISABLED_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
DEFAULT_OPENAI_BASE_URL = "http://localhost:8000/v1"
DEFAULT_OPENAI_API_KEY = "EMPTY"

# HTTP status codes that indicate the server is temporarily unavailable (e.g.
# vLLM engine core still loading).  We retry with exponential backoff.
_RETRYABLE_STATUSES = {502, 503, 504}
_MAX_RETRIES = 5
_RETRY_BACKOFF_BASE = 2.0  # seconds; doubled each retry


def clean_llm_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    return text.strip()


def parse_json_object(text: str) -> dict:
    cleaned = clean_llm_text(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return parsed if isinstance(parsed, dict) else {}


def create_openai_client(base_url: str | None = None, api_key: str | None = None):
    from openai import OpenAI

    # Per-request timeout in seconds. The OpenAI default (600s) is too short for
    # long generations on shared GPUs, where other jobs can slow decode to a
    # few tokens/s. Override with LLM_REQUEST_TIMEOUT.
    timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "3600"))
    return OpenAI(
        base_url=base_url or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        api_key=api_key or os.getenv("OPENAI_API_KEY", DEFAULT_OPENAI_API_KEY),
        timeout=timeout,
    )


def request_chat_completion(
    client,
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                extra_body=THINKING_DISABLED_EXTRA_BODY,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            last_exc = exc
            status = getattr(exc, "status_code", None)
            if status not in _RETRYABLE_STATUSES or attempt >= _MAX_RETRIES:
                raise
            wait = _RETRY_BACKOFF_BASE ** (attempt + 1)
            print(
                f"  [llm_utils] HTTP {status} on attempt {attempt + 1}/{_MAX_RETRIES + 1},"
                f" retrying in {wait:.0f}s..."
            )
            time.sleep(wait)
    # Should be unreachable — the last iteration either returns or raises
    raise last_exc  # type: ignore[misc]
