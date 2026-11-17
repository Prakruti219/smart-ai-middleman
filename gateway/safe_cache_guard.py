"""
Step 5: Safe Cache Guard.

Validates whether a high-similarity semantic cache candidate is safe to reuse
for the incoming prompt. Rejects semantic hits when:
  1. Negation presence differs (not, no, never, don't, doesn't, can't, cannot, won't, n't, without).
  2. The set of numbers differs (including comma-formatted numbers like 1,000 and decimals).
  3. Dates differ (e.g. 12 Dec vs 15 Dec, 2025-01-05, 5/1/2026).
  4. Currency amounts differ (₹, Rs, $, USD, INR).
"""

import re

# 1. Negation patterns: standalone negation words and any word ending with n't
_NEGATION_PATTERN = re.compile(
    r"(?:\b(?:not|no|never|cannot|without|don't|doesn't|can't|won't|\w+n't)\b|n't\b)",
    flags=re.IGNORECASE,
)

# 2. Month names for date matching
_MONTH_NAMES = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

# Date patterns:
# - ISO format: 2025-01-05
# - Slash/dash numeric format: 5/1/2026, 05-01-2026
# - Day Month (optional year): 12 Dec, 15th December 2025
# - Month Day (optional year): Dec 12, December 15, 2025
_DATE_PATTERN = re.compile(
    rf"(?:\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b"
    rf"|\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_NAMES}(?:\s*,?\s*\d{{2,4}})?\b"
    rf"|\b{_MONTH_NAMES}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{2,4}})?\b)",
    flags=re.IGNORECASE,
)

# 3. Currency patterns (symbol/code before amount, or amount before symbol/code)
_NUM_TOKEN = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_CURRENCY_BEFORE_PATTERN = re.compile(
    rf"(?:(?P<sym>₹|\$)|(?<!\w)(?P<code>rs\.?|inr|usd)(?!\w))\s*(?P<amt>{_NUM_TOKEN})\b",
    flags=re.IGNORECASE,
)
_CURRENCY_AFTER_PATTERN = re.compile(
    rf"\b(?P<amt>{_NUM_TOKEN})\s*(?:(?P<sym>₹|\$)|(?<!\w)(?P<code>rs\.?|inr|usd)(?!\w))",
    flags=re.IGNORECASE,
)

# 4. General number pattern (handles integers, comma-separated thousands like 1,000, and decimals)
_NUMBER_PATTERN = re.compile(rf"\b(?:{_NUM_TOKEN})\b")


def _normalize_apostrophes(text: str) -> str:
    """Normalize curly apostrophes to straight apostrophes for reliable regex matching."""
    return text.replace("’", "'").replace("‘", "'")


def _has_negation(text: str) -> bool:
    """Return True if the prompt contains any negation word or contraction."""
    normalized = _normalize_apostrophes(text)
    return bool(_NEGATION_PATTERN.search(normalized))


def _normalize_number(raw: str) -> str:
    """Normalize a number string by stripping commas and redundant leading/trailing zeros."""
    cleaned = raw.replace(",", "").strip()
    if "." in cleaned:
        int_part, dec_part = cleaned.split(".", 1)
        int_part = int_part.lstrip("0") or "0"
        dec_part = dec_part.rstrip("0")
        if dec_part:
            return f"{int_part}.{dec_part}"
        return int_part
    return cleaned.lstrip("0") or "0"


def _normalize_currency(raw_currency: str) -> str:
    """Normalize currency symbols/codes to canonical form."""
    token = raw_currency.strip().lower().rstrip(".")
    if token in ("₹", "rs", "inr"):
        return "INR"
    if token in ("$", "usd"):
        return "USD"
    return token.upper()


def _extract_dates(text: str) -> set[str]:
    """Extract and normalize date expressions from a prompt."""
    matches = _DATE_PATTERN.findall(text)
    normalized_dates: set[str] = set()
    for match in matches:
        cleaned = re.sub(r"\s+", " ", match.strip().lower())
        normalized_dates.add(cleaned)
    return normalized_dates


def _extract_currency_amounts(text: str) -> set[tuple[str, str]]:
    """Extract (currency, normalized_amount) pairs from a prompt."""
    results: set[tuple[str, str]] = set()
    for pattern in (_CURRENCY_BEFORE_PATTERN, _CURRENCY_AFTER_PATTERN):
        for match in pattern.finditer(text):
            cur = match.group("sym") or match.group("code") or ""
            amt = match.group("amt") or ""
            results.add((_normalize_currency(cur), _normalize_number(amt)))
    return results


def _extract_numbers(text: str) -> set[str]:
    """Extract all normalized numbers from a prompt."""
    return {_normalize_number(m.group(0)) for m in _NUMBER_PATTERN.finditer(text)}


def is_safe_to_reuse(new_prompt: str, cached_prompt: str) -> tuple[bool, str]:
    """
    Determine whether a cached semantic match is safe to reuse for `new_prompt`.

    Args:
        new_prompt: The incoming (or sanitized) prompt.
        cached_prompt: The candidate prompt retrieved from the semantic cache.

    Returns:
        A tuple of (allowed: bool, reason: str).
    """
    # 1. Check negation difference (one has negation, the other doesn't)
    if _has_negation(new_prompt) != _has_negation(cached_prompt):
        return False, "Negation mismatch between new prompt and cached prompt"

    # 2. Check date differences
    if _extract_dates(new_prompt) != _extract_dates(cached_prompt):
        return False, "Date mismatch between new prompt and cached prompt"

    # 3. Check currency amount differences
    if _extract_currency_amounts(new_prompt) != _extract_currency_amounts(cached_prompt):
        return False, "Currency amount mismatch between new prompt and cached prompt"

    # 4. Check numeric set differences
    if _extract_numbers(new_prompt) != _extract_numbers(cached_prompt):
        return False, "Number mismatch between new prompt and cached prompt"

    return True, "Safe to reuse"
