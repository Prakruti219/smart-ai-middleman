"""
Unit tests for LLM retry, fallback, and HTTP 503 resilience (gateway/llm.py & /v1/chat).
Uses mocks only — no real Gemini API calls are made.
Run with: pytest gateway/tests/test_llm_resilience.py -v
"""

from types import SimpleNamespace
from fastapi.testclient import TestClient

from gateway.config import MODEL_TIERS
from gateway.exact_cache import clear_exact_cache
from gateway.llm import call_gemini
from gateway.main import app


def setup_function():
    """Clear the exact-match cache before each test."""
    clear_exact_cache()


def _make_fake_result(text: str = "Mocked Gemini reply", prompt_tokens: int = 8, output_tokens: int = 15):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
        ),
    )


def test_retry_on_503_then_succeeds_on_small_model(monkeypatch):
    """
    Simulates two 503 UNAVAILABLE errors followed by success on the small model.
    Verifies wait durations (1s, 2s) and that no fallback model is needed.
    """
    sleep_calls: list[int] = []
    called_models: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str):
            called_models.append(model)
            if len(called_models) <= 2:
                raise RuntimeError("503 UNAVAILABLE: The model is overloaded. Please try again later.")
            return _make_fake_result("Recovered on retry 2")

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("gateway.llm.GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr("gateway.llm.genai.Client", FakeClient)
    monkeypatch.setattr("gateway.llm.time.sleep", lambda s: sleep_calls.append(s))

    text, in_tok, out_tok = call_gemini("What is semantic caching?", model_tier="small")

    assert text == "Recovered on retry 2"
    assert in_tok == 8
    assert out_tok == 15
    assert called_models == [MODEL_TIERS["small"]] * 3
    assert sleep_calls == [1, 2]


def test_small_model_exhausts_retries_and_falls_back_to_flagship(monkeypatch):
    """
    Simulates 503 UNAVAILABLE on all attempts (initial + 3 retries with 1s, 2s, 4s waits)
    for the small model, then succeeds when falling back to the flagship model from config.
    """
    sleep_calls: list[int] = []
    called_models: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str):
            called_models.append(model)
            if model == MODEL_TIERS["small"]:
                raise RuntimeError("503 UNAVAILABLE (high demand)")
            return _make_fake_result("Served by fallback model")

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("gateway.llm.GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr("gateway.llm.genai.Client", FakeClient)
    monkeypatch.setattr("gateway.llm.time.sleep", lambda s: sleep_calls.append(s))

    text, in_tok, out_tok = call_gemini("Explain fallback routing", model_tier="small")

    assert text == "Served by fallback model"
    assert in_tok == 8
    assert out_tok == 15
    # 4 attempts on small model (1 initial + 3 retries), then 1 attempt on flagship model
    assert called_models == [MODEL_TIERS["small"]] * 4 + [MODEL_TIERS["flagship"]]
    assert sleep_calls == [1, 2, 4]


def test_chat_endpoint_returns_clean_http_503_when_all_models_fail(monkeypatch):
    """
    Simulates persistent 503 UNAVAILABLE across both small and fallback models.
    Verifies POST /v1/chat returns HTTP 503 with a clean error message instead of crashing.
    """
    sleep_calls: list[int] = []
    called_models: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str):
            called_models.append(model)
            raise RuntimeError("503 UNAVAILABLE: high demand")

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("gateway.llm.GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr("gateway.llm.genai.Client", FakeClient)
    monkeypatch.setattr("gateway.llm.time.sleep", lambda s: sleep_calls.append(s))

    client = TestClient(app)
    resp = client.post("/v1/chat", json={"prompt": "Hello world"})

    assert resp.status_code == 503
    body = resp.json()
    assert "detail" in body
    assert "temporarily unavailable" in body["detail"].lower()
    # Both small and flagship models were tried 4 times each (1 initial + 3 retries)
    assert called_models == [MODEL_TIERS["small"]] * 4 + [MODEL_TIERS["flagship"]] * 4
    assert sleep_calls == [1, 2, 4, 1, 2, 4]
