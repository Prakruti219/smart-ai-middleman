"""
Unit tests for Step 7: SQLite Request Logger (gateway/request_logger.py and POST /v1/chat).
Uses mocks and a temporary SQLite database file — never calls Gemini or touches data/gateway.db.
Run with: pytest gateway/tests/test_request_logger.py -v
"""

import sqlite3
from fastapi.testclient import TestClient

import gateway.request_logger as request_logger
from gateway.exact_cache import clear_exact_cache
from gateway.main import app
from gateway.request_logger import init_db
from gateway.semantic_cache import clear_semantic_cache


def setup_function():
    """Ensure both exact and semantic caches are empty before each test."""
    clear_exact_cache()
    clear_semantic_cache()


def test_init_db_creates_requests_log_table_in_temp_db(tmp_path):
    """init_db creates parent directories and the requests_log table matching shared/schema.sql."""
    db_file = tmp_path / "nested" / "gateway_test.db"
    assert not db_file.exists()

    init_db(db_file)
    assert db_file.exists()

    with sqlite3.connect(db_file) as conn:
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='requests_log'"
        )
        assert cursor.fetchone() is not None

        col_info = conn.execute("PRAGMA table_info(requests_log)").fetchall()
        col_names = [row[1] for row in col_info]
        assert col_names == [
            "id",
            "timestamp",
            "prompt",
            "prompt_compressed",
            "response",
            "cache_result",
            "similarity",
            "guard_reason",
            "category",
            "model_used",
            "input_tokens",
            "output_tokens",
            "tokens_saved",
            "latency_ms",
            "was_false_hit",
        ]


def test_miss_exact_hit_and_semantic_hit_each_log_one_row(tmp_path, monkeypatch):
    """
    A miss, an exact_hit, and a semantic_hit through POST /v1/chat each insert
    one row into requests_log with accurate column values.
    """
    db_file = tmp_path / "requests_test.db"
    monkeypatch.setattr(request_logger, "DB_PATH", db_file)

    def fake_call_gemini(prompt: str, model_tier: str = "small"):
        return ("Go to Settings > Security to reset your password.", 10, 20)

    monkeypatch.setattr("gateway.main.call_gemini", fake_call_gemini)
    client = TestClient(app)

    # 1. Miss
    r1 = client.post(
        "/v1/chat",
        json={"prompt": "Please tell me how can I reset my account password?"},
    )
    assert r1.status_code == 200
    assert r1.json()["cache_result"] == "miss"

    # 2. Exact hit (same sanitized prompt after removing 'Please')
    r2 = client.post(
        "/v1/chat",
        json={"prompt": "tell me how can I reset my account password?"},
    )
    assert r2.status_code == 200
    assert r2.json()["cache_result"] == "exact_hit"

    # 3. Semantic hit (paraphrased prompt above 0.80 cosine similarity)
    r3 = client.post(
        "/v1/chat",
        json={"prompt": "tell me how do I reset my account password?"},
    )
    assert r3.status_code == 200
    assert r3.json()["cache_result"] == "semantic_hit"

    with sqlite3.connect(db_file) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM requests_log ORDER BY id ASC").fetchall()

    assert len(rows) == 3

    # Row 1: miss
    assert rows[0]["prompt"] == "Please tell me how can I reset my account password?"
    assert rows[0]["prompt_compressed"] == "tell me how can I reset my account password?"
    assert rows[0]["response"] == "Go to Settings > Security to reset your password."
    assert rows[0]["cache_result"] == "miss"
    assert rows[0]["model_used"] == "small"
    assert rows[0]["input_tokens"] == 10
    assert rows[0]["output_tokens"] == 20
    assert rows[0]["tokens_saved"] == 1  # 'Please' stripped
    assert rows[0]["timestamp"].endswith("Z")
    assert rows[0]["was_false_hit"] is None

    # Row 2: exact_hit
    assert rows[1]["cache_result"] == "exact_hit"
    assert rows[1]["model_used"] == "none"
    assert rows[1]["similarity"] is None
    assert rows[1]["input_tokens"] == 0
    assert rows[1]["output_tokens"] == 0
    assert rows[1]["tokens_saved"] == 30

    # Row 3: semantic_hit
    assert rows[2]["cache_result"] == "semantic_hit"
    assert rows[2]["model_used"] == "none"
    assert rows[2]["similarity"] is not None and rows[2]["similarity"] >= 0.80
    assert rows[2]["input_tokens"] == 0
    assert rows[2]["output_tokens"] == 0
    assert rows[2]["tokens_saved"] == 30


def test_logging_failure_does_not_break_endpoint(monkeypatch):
    """If SQLite raises an error during logging, POST /v1/chat still returns 200 OK."""
    monkeypatch.setattr(
        "gateway.main.call_gemini",
        lambda prompt, model_tier="small": ("Still works!", 5, 10),
    )

    def broken_connect(*args, **kwargs):
        raise sqlite3.OperationalError("Simulated SQLite disk failure")

    monkeypatch.setattr("gateway.request_logger.sqlite3.connect", broken_connect)

    client = TestClient(app)
    resp = client.post("/v1/chat", json={"prompt": "What is the capital of France?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["response"] == "Still works!"
    assert data["cache_result"] == "miss"
