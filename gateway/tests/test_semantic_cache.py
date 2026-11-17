"""
Unit tests for Step 4: Semantic Cache (gateway/semantic_cache.py and POST /v1/chat).
Uses sentence-transformers (all-MiniLM-L6-v2) + persistent ChromaDB and mocks Gemini (no real API calls).
Run with: pytest gateway/tests/test_semantic_cache.py -v
"""

from fastapi.testclient import TestClient

from gateway.config import SIMILARITY_THRESHOLD
from gateway.exact_cache import clear_exact_cache
from gateway.main import app
from gateway.semantic_cache import (
    clear_semantic_cache,
    search_semantic_cache,
    store_semantic_cache,
)


def setup_function():
    """Ensure both exact and semantic caches are empty before each test."""
    clear_exact_cache()
    clear_semantic_cache()


def test_semantic_cache_hit_and_miss_with_similarity_score():
    """
    Storing a prompt in ChromaDB and querying a closely paraphrased prompt
    returns hit=True and similarity >= 0.80, while an unrelated prompt returns hit=False.
    """
    store_semantic_cache(
        sanitized_prompt="how can i reset my account password",
        response="Go to Settings > Security > Reset Password.",
        input_tokens=10,
        output_tokens=20,
    )

    # Paraphrased prompt should exceed the 0.80 cosine similarity threshold
    hit_result = search_semantic_cache(
        "how do i reset my account password",
        threshold=SIMILARITY_THRESHOLD,
    )
    assert hit_result["hit"] is True
    assert hit_result["response"] == "Go to Settings > Security > Reset Password."
    assert hit_result["similarity"] >= SIMILARITY_THRESHOLD
    assert hit_result["tokens_used"] == 30

    # Unrelated prompt should fall below the 0.80 threshold
    miss_result = search_semantic_cache(
        "what is the boiling point of water at sea level",
        threshold=SIMILARITY_THRESHOLD,
    )
    assert miss_result["hit"] is False
    assert miss_result["response"] is None
    assert 0.0 <= miss_result["similarity"] < SIMILARITY_THRESHOLD


def test_chat_endpoint_semantic_hit_and_miss_without_calling_gemini(monkeypatch):
    """
    1. First prompt misses both caches, calls mocked LLM, and stores in ChromaDB.
    2. Closely paraphrased prompt misses exact cache, hits ChromaDB (similarity >= 0.80),
       returns cache_result='semantic_hit', model_used='none', similarity score, and skips LLM.
    3. Unrelated prompt misses both caches (similarity < 0.80) and calls mocked LLM.
    """
    llm_calls: list[str] = []

    def fake_call_gemini(prompt: str, model_tier: str = "small"):
        llm_calls.append(prompt)
        return (f"Mocked response for: {prompt}", 12, 23)

    monkeypatch.setattr("gateway.main.call_gemini", fake_call_gemini)
    client = TestClient(app)

    # 1. Initial prompt -> miss, calls mocked LLM, stores in exact + semantic cache
    resp1 = client.post(
        "/v1/chat",
        json={"prompt": "How can I reset my account password?"},
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["cache_result"] == "miss"
    assert data1["model_used"] == "small"
    assert data1["similarity"] == 0.0
    assert len(llm_calls) == 1

    # 2. Paraphrased prompt (not an exact match) -> semantic_hit from ChromaDB
    resp2 = client.post(
        "/v1/chat",
        json={"prompt": "How do I reset my account password?"},
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["response"] == data1["response"]
    assert data2["cache_result"] == "semantic_hit"
    assert data2["model_used"] == "none"
    assert data2["similarity"] >= SIMILARITY_THRESHOLD
    assert data2["input_tokens"] == 0
    assert data2["output_tokens"] == 0
    assert data2["tokens_saved"] == 35  # 12 + 23 tokens from original call
    assert len(llm_calls) == 1  # Mocked LLM was NOT called again

    # 3. Unrelated prompt -> semantic miss (similarity < 0.80), calls mocked LLM
    resp3 = client.post(
        "/v1/chat",
        json={"prompt": "What is the capital city of Japan?"},
    )
    assert resp3.status_code == 200
    data3 = resp3.json()
    assert data3["cache_result"] == "miss"
    assert data3["model_used"] == "small"
    assert data3["similarity"] < SIMILARITY_THRESHOLD
    assert len(llm_calls) == 2
