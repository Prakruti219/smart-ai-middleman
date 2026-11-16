"""
Unit tests for Step 3: Exact-Match Cache (gateway/exact_cache.py and /v1/chat).
Run with: pytest gateway/tests/test_exact_cache.py -v
"""

from fastapi.testclient import TestClient

from gateway.exact_cache import clear_exact_cache, get_exact_cache, set_exact_cache
from gateway.main import app


def setup_function():
    """Ensure a clean in-memory cache before each test."""
    clear_exact_cache()


def test_exact_cache_store_and_case_insensitive_lookup():
    """Storing a prompt retrieves it regardless of casing."""
    set_exact_cache("Cancel my order", "Order cancelled.", input_tokens=10, output_tokens=25)

    hit = get_exact_cache("cancel my order")
    assert hit is not None
    assert hit["response"] == "Order cancelled."
    assert hit["tokens_used"] == 35


def test_exact_cache_miss_returns_none():
    """Looking up an unseen prompt returns None."""
    assert get_exact_cache("nonexistent prompt") is None


def test_chat_endpoint_miss_then_exact_hit(monkeypatch):
    """
    First call to /v1/chat should be a 'miss' (calls LLM).
    Second call (even with different casing/filler words) should be an 'exact_hit'
    with model_used='none', output_tokens=0, and tokens_saved equal to original call tokens.
    """
    call_count = 0

    def fake_call_gemini(prompt: str, model_tier: str = "small"):
        nonlocal call_count
        call_count += 1
        return ("Semantic caching stores responses by meaning.", 12, 28)

    monkeypatch.setattr("gateway.main.call_gemini", fake_call_gemini)
    client = TestClient(app)

    # 1st request -> cache miss, calls LLM
    resp1 = client.post("/v1/chat", json={"prompt": "Explain semantic caching in one sentence."})
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["cache_result"] == "miss"
    assert data1["model_used"] == "small"
    assert data1["input_tokens"] == 12
    assert data1["output_tokens"] == 28
    assert call_count == 1

    # 2nd request (with 'Please' + extra spaces + uppercase) -> sanitizes & lowercases to same key
    resp2 = client.post(
        "/v1/chat",
        json={"prompt": "Please   EXPLAIN semantic caching in one sentence."},
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["response"] == data1["response"]
    assert data2["cache_result"] == "exact_hit"
    assert data2["model_used"] == "none"
    assert data2["input_tokens"] == 0
    assert data2["output_tokens"] == 0
    assert data2["tokens_saved"] == 40  # 12 input + 28 output from the original call
    assert call_count == 1  # LLM was NOT called a second time
