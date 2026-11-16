"""
Gemini LLM client wrapper.
Forwards prompts to Google Gemini and extracts raw token counts.
Includes retry backoff on HTTP 503/429 (1s, 2s, 4s) and fallback to the
alternate model tier from gateway.config.
"""

import time
from google import genai
from gateway.config import GEMINI_API_KEY, MODEL_TIERS

RETRY_DELAYS: tuple[int, ...] = (1, 2, 4)


class LLMUnavailableError(RuntimeError):
    """Raised when the Gemini API remains unavailable after all retries and model fallback."""


def is_retryable_error(exc: Exception) -> bool:
    """Return True if the exception represents a transient 503 or 429 error from Gemini."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in (429, 503):
        return True

    msg = str(exc).lower()
    retryable_markers = (
        "503",
        "429",
        "unavailable",
        "resource_exhausted",
        "rate limit",
        "too many requests",
        "high demand",
    )
    return any(marker in msg for marker in retryable_markers)


def _get_fallback_model_name(model_tier: str) -> str | None:
    """Return the other model name from config to use as a fallback."""
    primary_model = MODEL_TIERS.get(model_tier, MODEL_TIERS["small"])
    fallback_tier = "flagship" if model_tier == "small" else "small"
    fallback_model = MODEL_TIERS.get(fallback_tier)
    if fallback_model and fallback_model != primary_model:
        return fallback_model
    return None


def _call_model_with_retries(client: genai.Client, model_name: str, prompt: str):
    """
    Call Gemini generate_content for a single model, retrying up to 3 times
    on 503/429 with waits of 1s, 2s, and 4s.
    """
    last_exc: Exception | None = None
    max_attempts = len(RETRY_DELAYS) + 1  # 1 initial attempt + 3 retries

    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
        except Exception as exc:
            if not is_retryable_error(exc):
                raise
            last_exc = exc
            if attempt < len(RETRY_DELAYS):
                time.sleep(RETRY_DELAYS[attempt])

    assert last_exc is not None
    raise last_exc


def call_gemini(prompt: str, model_tier: str = "small") -> tuple[str, int, int]:
    """
    Send a prompt to the Gemini API for the chosen model tier ('small' or 'flagship').
    Retries up to 3 times (1s, 2s, 4s) on 503/429 errors, then falls back to the
    other model configured in gateway.config if the primary model still fails.

    Args:
        prompt: The text prompt to send to the LLM.
        model_tier: Either 'small' or 'flagship' (per CONTRACT.md).

    Returns:
        A tuple of (response_text, input_tokens, output_tokens).

    Raises:
        LLMUnavailableError: If all retries and fallback model attempts fail.
    """
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing or not set in .env. "
            "Please add a valid GEMINI_API_KEY to your .env file."
        )

    primary_model = MODEL_TIERS.get(model_tier, MODEL_TIERS["small"])
    fallback_model = _get_fallback_model_name(model_tier)
    models_to_try = [primary_model] + ([fallback_model] if fallback_model else [])

    client = genai.Client(api_key=GEMINI_API_KEY)
    result = None

    for idx, model_name in enumerate(models_to_try):
        try:
            result = _call_model_with_retries(client, model_name, prompt)
            break
        except Exception as exc:
            if not is_retryable_error(exc):
                raise
            if idx == len(models_to_try) - 1:
                raise LLMUnavailableError(
                    "LLM service is temporarily unavailable due to high demand. "
                    "Please try again shortly."
                ) from exc

    response_text = (result.text if result else "") or ""

    # Extract raw token counts from Gemini's usage_metadata
    usage = getattr(result, "usage_metadata", None)
    input_tokens = getattr(usage, "prompt_token_count", None) or len(prompt.split())
    output_tokens = getattr(usage, "candidates_token_count", None) or len(response_text.split())

    return response_text, int(input_tokens), int(output_tokens)
