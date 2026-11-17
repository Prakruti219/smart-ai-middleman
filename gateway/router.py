"""
Step 6: Rule-based Complexity Router.

Classifies a prompt into ('small' | 'flagship', reason) using lightweight
heuristics (length, reasoning/analysis keywords, code signals, multi-part
questions, and short factual patterns) without making any extra AI calls.
"""

import re

from gateway.config import (
    ROUTER_CODE_SIGNALS,
    ROUTER_REASONING_KEYWORDS,
    ROUTER_SIMPLE_KEYWORDS,
    ROUTER_WORD_COUNT_LIMIT,
)

# Numbered list pattern (e.g. "1. ... 2. ..." or "1) ... 2) ...")
_NUMBERED_LIST_PATTERN = re.compile(r"(?:^|\s)1[.)]\s+.+(?:^|\s)2[.)]\s+", flags=re.DOTALL)

# Stack trace line pattern (e.g. 'File "app.py", line 42')
_STACK_TRACE_PATTERN = re.compile(r'file\s+".+",\s+line\s+\d+', flags=re.IGNORECASE)

# Split "explain ... why" pattern
_EXPLAIN_WHY_PATTERN = re.compile(r"\bexplain\b.+\bwhy\b", flags=re.IGNORECASE)


def classify_complexity(prompt: str) -> tuple[str, str]:
    """
    Score a prompt using rule-based signals and return (model_tier, reason).

    Args:
        prompt: The user or sanitized prompt string.

    Returns:
        A tuple of ('small' | 'flagship', reason). Defaults to 'small' when unsure.
    """
    if not prompt or not prompt.strip():
        return "small", "Empty prompt defaults to small model"

    text = prompt.strip()
    lower_text = text.lower()
    words = text.split()
    word_count = len(words)

    score = 0
    reasons: list[str] = []

    # 1. Length signal: long prompts (> ROUTER_WORD_COUNT_LIMIT words) push toward flagship
    if word_count > ROUTER_WORD_COUNT_LIMIT:
        score += 2
        reasons.append(f"long prompt ({word_count} words > {ROUTER_WORD_COUNT_LIMIT})")

    # 2. Code / stack trace signals
    matched_code_signals = [sig.strip() for sig in ROUTER_CODE_SIGNALS if sig.lower() in lower_text]
    if _STACK_TRACE_PATTERN.search(text):
        matched_code_signals.append("stack trace")
    if matched_code_signals:
        score += 2
        reasons.append(f"code/technical signals ({', '.join(matched_code_signals)})")

    # 3. Reasoning / analysis keywords
    matched_reasoning = [kw for kw in ROUTER_REASONING_KEYWORDS if kw.lower() in lower_text]
    if "explain why" not in matched_reasoning and _EXPLAIN_WHY_PATTERN.search(lower_text):
        matched_reasoning.append("explain why")
    if matched_reasoning:
        score += 2
        reasons.append(f"reasoning keywords ({', '.join(matched_reasoning)})")

    # 4. Multi-part questions (multiple question marks or numbered lists)
    question_marks = text.count("?")
    if question_marks >= 2 or _NUMBERED_LIST_PATTERN.search(text):
        score += 2
        reasons.append("multi-part question or numbered list")

    # 5. Short factual questions push toward small
    matched_simple = [kw for kw in ROUTER_SIMPLE_KEYWORDS if kw.lower() in lower_text]
    if matched_simple and word_count <= 25 and score == 0:
        score -= 1
        reasons.append(f"short factual question ({', '.join(matched_simple)})")

    if score >= 2:
        return "flagship", "; ".join(reasons)

    if reasons:
        return "small", "; ".join(reasons)
    return "small", f"default to small model (short/simple prompt, {word_count} words)"
