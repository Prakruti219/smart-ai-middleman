"""
Shared pytest fixtures for gateway unit tests.
Isolates the persistent ChromaDB store and SQLite DB into temporary directories
during test runs and clears both exact and semantic caches before every test.
"""

import pytest

import gateway.request_logger as request_logger
import gateway.semantic_cache as semantic_cache
from gateway.exact_cache import clear_exact_cache


@pytest.fixture(scope="session", autouse=True)
def isolate_chroma_dir(tmp_path_factory):
    """Use an isolated persistent ChromaDB directory for the test session."""
    chroma_test_dir = tmp_path_factory.mktemp("chroma_test")
    semantic_cache.CHROMA_PERSIST_DIR = chroma_test_dir
    semantic_cache._chroma_client = None
    yield


@pytest.fixture(autouse=True)
def clear_caches_and_isolate_db(tmp_path, monkeypatch):
    """Ensure every test starts with empty caches and a temporary SQLite DB file."""
    temp_db = tmp_path / "test_gateway.db"
    monkeypatch.setattr(request_logger, "DB_PATH", temp_db)
    clear_exact_cache()
    semantic_cache.clear_semantic_cache()
    yield
    clear_exact_cache()
    semantic_cache.clear_semantic_cache()
