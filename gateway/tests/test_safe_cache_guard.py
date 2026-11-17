"""
Unit tests for Step 5: Safe Cache Guard (gateway/safe_cache_guard.py and POST /v1/chat).
Uses mocks only — no real Gemini API calls are made.
Run with: pytest gateway/tests/test_safe_cache_guard.py -v
"""

import logging
from fastapi.testclient import TestClient

from gateway.exact_cache import clear_exact_cache
from gateway.main import app
from gateway.safe_cache_guard import is_safe_to_reuse
from gateway.semantic_cache import clear_semantic_cache


def setup_function():
    """Ensure both exact and semantic caches are empty before each test."""
    clear_exact_cache()
    clear_semantic_cache()


def test_rejects_negation_difference_cancel_order():
    """'cancel my order' vs 'don't cancel my order' -> rejected."""
    allowed, reason = is_safe_to_reuse("cancel my order", "don't cancel my order")
    assert allowed is False
    assert "negation" in reason.lower()


def test_rejects_number_difference_transfer():
    """'transfer 500' vs 'transfer 5000' (plus commas and decimals) -> rejected."""
    allowed, reason = is_safe_to_reuse("transfer 500", "transfer 5000")
    assert allowed is False
    assert "number" in reason.lower()

    allowed_comma, _ = is_safe_to_reuse("transfer 1,000", "transfer 2,000")
    assert allowed_comma is False

    allowed_dec, _ = is_safe_to_reuse("pay 12.50", "pay 12.75")
    assert allowed_dec is False


def test_rejects_negation_capital_of_france():
    """'Which city is the capital of France?' vs 'Which city is NOT the capital of France?' -> rejected."""
    allowed, reason = is_safe_to_reuse(
        "Which city is the capital of France?",
        "Which city is NOT the capital of France?",
    )
    assert allowed is False
    assert "negation" in reason.lower()


def test_rejects_different_dates():
    """Different dates (12 Dec vs 15 Dec, ISO dates, slash dates) -> rejected."""
    allowed1, reason1 = is_safe_to_reuse(
        "Book my flight for 12 Dec",
        "Book my flight for 15 Dec",
    )
    assert allowed1 is False
    assert "date" in reason1.lower()

    allowed2, _ = is_safe_to_reuse(
        "Check status for 2025-01-05",
        "Check status for 2025-01-06",
    )
    assert allowed2 is False

    allowed3, _ = is_safe_to_reuse(
        "Meeting on 5/1/2026",
        "Meeting on 6/1/2026",
    )
    assert allowed3 is False


def test_rejects_different_currency_amounts():
    """Different currency amounts or symbols (₹, Rs, $, USD, INR) -> rejected."""
    allowed1, _ = is_safe_to_reuse("Send ₹500 to Rahul", "Send ₹5000 to Rahul")
    assert allowed1 is False

    allowed2, _ = is_safe_to_reuse("Send $500 to Rahul", "Send INR 500 to Rahul")
    assert allowed2 is False


def test_allows_safe_paraphrase_capital_of_france():
    """'What is the capital of France?' vs 'Which city is the capital of France?' -> allowed."""
    allowed, _ = is_safe_to_reuse(
        "What is the capital of France?",
        "Which city is the capital of France?",
    )
    assert allowed is True


def test_endpoint_guard_rejection_becomes_miss(monkeypatch, caplog):
    """
    When ChromaDB finds a semantic candidate above the 0.80 threshold,
    if Safe Cache Guard rejects it (e.g., 'transfer 500 to savings' vs 'transfer 5000 to savings'),
    POST /v1/chat logs the rejection reason, calls the LLM, stores the new result,
    and returns cache_result == 'miss'.
    """
    llm_calls: list[str] = []

    def fake_call_gemini(prompt: str, model_tier: str = "small"):
        llm_calls.append(prompt)
        return (f"Executed: {prompt}", 10, 15)

    monkeypatch.setattr("gateway.main.call_gemini", fake_call_gemini)
    client = TestClient(app)

    # 1. Seed the cache with 'transfer 500 to my savings account'
    resp1 = client.post(
        "/v1/chat",
        json={"prompt": "transfer 500 to my savings account"},
    )
    assert resp1.status_code == 200
    assert resp1.json()["cache_result"] == "miss"
    assert len(llm_calls) == 1

    # 2. Send a highly similar prompt where only the number differs (500 vs 5000).
    #    Cosine similarity is well above 0.80, so ChromaDB returns a candidate hit,
    #    but Safe Cache Guard rejects it -> endpoint treats it as a 'miss' and calls LLM.
    with caplog.at_level(logging.INFO, logger="gateway.main"):
        resp2 = client.post(
            "/v1/chat",
            json={"prompt": "transfer 5000 to my savings account"},
        )

    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["cache_result"] == "miss"
    assert data2["response"] == "Executed: transfer 5000 to my savings account"
    assert len(llm_calls) == 2
    assert any("Safe Cache Guard rejected semantic hit" in rec.message for rec in caplog.records)
