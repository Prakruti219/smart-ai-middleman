"""
Gemini LLM client wrapper.
Forwards prompts to Google Gemini and extracts raw token counts.
"""

from google import genai
from gateway.config import GEMINI_API_KEY, MODEL_TIERS


def call_gemini(prompt: str, model_tier: str = "small") -> tuple[str, int, int]:
    """
    Send a prompt to the Gemini API for the chosen model tier ('small' or 'flagship').

    Args:
        prompt: The text prompt to send to the LLM.
        model_tier: Either 'small' or 'flagship' (per CONTRACT.md).

    Returns:
        A tuple of (response_text, input_tokens, output_tokens).
    """
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing or not set in .env. "
            "Please add a valid GEMINI_API_KEY to your .env file."
        )

    # Look up the concrete Gemini model name for the requested tier
    model_name = MODEL_TIERS.get(model_tier, MODEL_TIERS["small"])

    # Initialize the official Google GenAI client and generate a response
    client = genai.Client(api_key=GEMINI_API_KEY)
    result = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )

    response_text = result.text or ""

    # Extract raw token counts from Gemini's usage_metadata
    usage = getattr(result, "usage_metadata", None)
    input_tokens = getattr(usage, "prompt_token_count", None) or len(prompt.split())
    output_tokens = getattr(usage, "candidates_token_count", None) or len(response_text.split())

    return response_text, int(input_tokens), int(output_tokens)
