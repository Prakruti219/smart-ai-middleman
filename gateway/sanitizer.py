"""
Step 2: Prompt Sanitizer (Prompt Compression).

Cleans incoming user prompts before caching and LLM forwarding:
  1. Removes polite filler phrases ("please", "could you kindly", "I was wondering if", etc.)
  2. Collapses repeated spaces, tabs, and newlines into a single space
  3. Trims leading/trailing whitespace and leftover leading commas

IMPORTANT SAFETY RULE:
  Never removes negation words (not, don't, never, no, etc.) or numbers/amounts.
"""

import re

# Ordered from longest to shortest so multi-word phrases match before single words.
# None of these contain negations or numbers.
FILLER_PHRASES: list[str] = [
    r"i was wondering if you could",
    r"i was wondering if",
    r"would you be so kind as to",
    r"could you kindly",
    r"would you kindly",
    r"can you kindly",
    r"could you please",
    r"would you please",
    r"can you please",
    r"thanks in advance",
    r"thank you in advance",
    r"thank you so much",
    r"thank you",
    r"thanks",
    r"kindly",
    r"please",
]

# Pre-compile a single case-insensitive regex matching any filler phrase at word boundaries,
# optionally followed by a comma.
_FILLER_PATTERN = re.compile(
    r"\b(?:" + "|".join(FILLER_PHRASES) + r")\b[,]?",
    flags=re.IGNORECASE,
)


def sanitize_prompt(prompt: str) -> str:
    """
    Remove polite filler phrases and normalize whitespace while strictly
    preserving negations (not, don't, never, no) and numbers.

    Args:
        prompt: Raw user prompt.

    Returns:
        Cleaned/compressed prompt string.
    """
    if not prompt:
        return ""

    # 1. Collapse repeated spaces, tabs, and newlines into a single space first
    #    so multi-word filler phrases match even if the user typed extra spaces inside them.
    cleaned = re.sub(r"\s+", " ", prompt).strip()

    # 2. Remove polite filler phrases (case-insensitive)
    cleaned = _FILLER_PATTERN.sub(" ", cleaned)

    # 3. Clean up leftover spaces and any stray leading/trailing commas
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Fallback: if the prompt consisted ONLY of filler words (e.g. "Please"),
    # keep the whitespace-normalized original so we never send an empty prompt.
    if not cleaned:
        return re.sub(r"\s+", " ", prompt).strip()

    return cleaned
