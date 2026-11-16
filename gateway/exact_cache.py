"""
Step 3: Exact-Match Cache.

Uses an in-memory dictionary keyed by the lowercased sanitized prompt.
Stores the LLM response along with the total tokens the original LLM call used,
so cache hits can report exact `tokens_saved` without calling the LLM again.
"""

from typing import TypedDict


class ExactCacheEntry(TypedDict):
    response: str
    input_tokens: int
    output_tokens: int
    tokens_used: int  # input_tokens + output_tokens from the original LLM call


# In-memory dictionary: { lowercased_sanitized_prompt: ExactCacheEntry }
_EXACT_CACHE: dict[str, ExactCacheEntry] = {}


def make_cache_key(sanitized_prompt: str) -> str:
    """Normalize the sanitized prompt to a lowercase key for exact matching."""
    return sanitized_prompt.strip().lower()


def get_exact_cache(sanitized_prompt: str) -> ExactCacheEntry | None:
    """
    Look up a sanitized prompt in the exact-match cache.

    Returns:
        The stored ExactCacheEntry on a hit, or None on a miss.
    """
    key = make_cache_key(sanitized_prompt)
    return _EXACT_CACHE.get(key)


def set_exact_cache(
    sanitized_prompt: str,
    response: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    """
    Store an LLM response and its token usage in the exact-match cache.
    """
    key = make_cache_key(sanitized_prompt)
    _EXACT_CACHE[key] = {
        "response": response,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens_used": input_tokens + output_tokens,
    }


def clear_exact_cache() -> None:
    """Clear all entries from the exact-match cache (used in unit tests)."""
    _EXACT_CACHE.clear()
