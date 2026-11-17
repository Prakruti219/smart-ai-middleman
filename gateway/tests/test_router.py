"""
Unit tests for Step 6: Complexity Router (gateway/router.py and POST /v1/chat).
Uses mocks only — no real Gemini API calls are made.
Run with: pytest gateway/tests/test_router.py -v
"""

import logging
from types import SimpleNamespace
from fastapi.testclient import TestClient

from gateway.config import MODEL_TIERS
from gateway.exact_cache import clear_exact_cache
from gateway.llm import call_gemini
from gateway.main import app
from gateway.router import classify_complexity
from gateway.semantic_cache import clear_semantic_cache


def setup_function():
    """Ensure both exact and semantic caches are empty before each test."""
    clear_exact_cache()
    clear_semantic_cache()


def test_short_factual_prompt_routes_to_small():
    """'What is the capital of France?' -> ('small', reason)."""
    tier, reason = classify_complexity("What is the capital of France?")
    assert tier == "small"
    assert reason


def test_reasoning_and_comparison_prompt_routes_to_flagship():
    """'Explain step by step why quicksort is O(n log n) and compare it with mergesort' -> ('flagship', reason)."""
    prompt = "Explain step by step why quicksort is O(n log n) and compare it with mergesort"
    tier, reason = classify_complexity(prompt)
    assert tier == "flagship"
    assert "reasoning" in reason.lower()


def test_code_block_prompt_routes_to_flagship():
    """A prompt containing a code block -> ('flagship', reason)."""
    prompt = "Review this code:\n```python\ndef fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n```"
    tier, reason = classify_complexity(prompt)
    assert tier == "flagship"
    assert "code" in reason.lower()


def test_very_long_prompt_routes_to_flagship():
    """A very long prompt (> 60 words) -> ('flagship', reason)."""
    long_prompt = " ".join(["context"] * 75)
    tier, reason = classify_complexity(long_prompt)
    assert tier == "flagship"
    assert "long prompt" in reason.lower()


def test_endpoint_routes_complex_to_flagship_and_simple_to_small(monkeypatch, caplog):
    """
    Endpoint test showing POST /v1/chat returns model_used='flagship' for a complex
    prompt and model_used='small' for a simple prompt (and logs routing reasons).
    """
    recorded_tiers: list[str] = []

    def fake_call_gemini(prompt: str, model_tier: str = "small"):
        recorded_tiers.append(model_tier)
        return (f"Response from {model_tier}", 15, 30)

    monkeypatch.setattr("gateway.main.call_gemini", fake_call_gemini)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="gateway.main"):
        # 1. Complex prompt -> flagship
        resp_complex = client.post(
            "/v1/chat",
            json={
                "prompt": "Explain step by step why quicksort is O(n log n) and compare it with mergesort"
            },
        )
        assert resp_complex.status_code == 200
        data_complex = resp_complex.json()
        assert data_complex["cache_result"] == "miss"
        assert data_complex["model_used"] == "flagship"

        # 2. Simple prompt -> small
        resp_simple = client.post(
            "/v1/chat",
            json={"prompt": "What is the capital of France?"},
        )
        assert resp_simple.status_code == 200
        data_simple = resp_simple.json()
        assert data_simple["cache_result"] == "miss"
        assert data_simple["model_used"] == "small"

    assert recorded_tiers == ["flagship", "small"]
    assert any("Complexity router selected" in rec.message for rec in caplog.records)


def test_flagship_failure_falls_back_to_small_model(monkeypatch):
    """
    If the flagship model fails with 503/429 across retries, call_gemini falls back
    to the small model from config.
    """
    called_models: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str):
            called_models.append(model)
            if model == MODEL_TIERS["flagship"]:
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(
                text="Fallback from small model",
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=20),
            )

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("gateway.llm.GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr("gateway.llm.genai.Client", FakeClient)
    monkeypatch.setattr("gateway.llm.time.sleep", lambda s: None)

    text, in_tok, out_tok = call_gemini("Analyze trade-offs", model_tier="flagship")
    assert text == "Fallback from small model"
    assert called_models == [MODEL_TIERS["flagship"]] * 4 + [MODEL_TIERS["small"]]
