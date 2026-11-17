"""
Step 7: SQLite Request Logger.

Logs every /v1/chat request into the `requests_log` table defined in `shared/schema.sql`
and `CONTRACT.md` (stored at `data/gateway.db` via `gateway.config.DB_PATH`).
All database operations are wrapped in try/except so logging errors never crash the API.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import sqlite3

from gateway.config import DB_PATH, SCHEMA_SQL_PATH

logger = logging.getLogger(__name__)

VALID_CATEGORIES = ("faq", "numeric", "action", "general")
_ACTION_PATTERN = re.compile(
    r"\b(?:cancel|delete|remove|reset|update|book|schedule|change|close|open|order|subscribe|unsubscribe)\b",
    flags=re.IGNORECASE,
)
_NUMERIC_PATTERN = re.compile(
    r"(?:₹|\$|\b(?:rs\.?|inr|usd|transfer|pay|refund|balance|amount|price|cost|sum|calculate)\b|\b\d+(?:\.\d+)?\b)",
    flags=re.IGNORECASE,
)
_FAQ_PATTERN = re.compile(
    r"^\s*(?:what|how|why|when|where|who|which|can|could|is|are|do|does)\b",
    flags=re.IGNORECASE,
)


def infer_category(prompt: str) -> str:
    """
    Classify a prompt into one of the four CONTRACT.md categories:
    'faq' | 'numeric' | 'action' | 'general'.
    """
    if not prompt:
        return "general"
    if _ACTION_PATTERN.search(prompt):
        return "action"
    if _NUMERIC_PATTERN.search(prompt):
        return "numeric"
    if _FAQ_PATTERN.search(prompt) or "?" in prompt:
        return "faq"
    return "general"


def init_db(db_path: Path | str | None = None) -> None:
    """
    Ensure the database parent directory and `requests_log` table exist
    using the canonical DDL in `shared/schema.sql`.
    """
    target_path = Path(db_path) if db_path is not None else Path(DB_PATH)
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        schema_sql = Path(SCHEMA_SQL_PATH).read_text(encoding="utf-8")
        with sqlite3.connect(target_path) as conn:
            conn.executescript(schema_sql)
            conn.commit()
    except Exception:
        logger.exception("Failed to initialize SQLite database at %s", target_path)


def log_request(
    *,
    prompt: str,
    prompt_compressed: str | None = None,
    response: str | None = None,
    cache_result: str,
    similarity: float | None = None,
    guard_reason: str | None = None,
    category: str | None = None,
    model_used: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    tokens_saved: int = 0,
    latency_ms: int = 0,
    was_false_hit: int | None = None,
    timestamp: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """
    Insert one row into `requests_log` for a `/v1/chat` request.
    Never raises: any SQLite or I/O error is caught and logged.
    """
    target_path = Path(db_path) if db_path is not None else Path(DB_PATH)
    try:
        init_db(target_path)

        ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        resolved_category = category if category in VALID_CATEGORIES else infer_category(prompt)

        with sqlite3.connect(target_path) as conn:
            conn.execute(
                """
                INSERT INTO requests_log (
                    timestamp,
                    prompt,
                    prompt_compressed,
                    response,
                    cache_result,
                    similarity,
                    guard_reason,
                    category,
                    model_used,
                    input_tokens,
                    output_tokens,
                    tokens_saved,
                    latency_ms,
                    was_false_hit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    prompt,
                    prompt_compressed,
                    response,
                    cache_result,
                    similarity,
                    guard_reason,
                    resolved_category,
                    model_used,
                    int(input_tokens),
                    int(output_tokens),
                    int(tokens_saved),
                    int(latency_ms),
                    was_false_hit,
                ),
            )
            conn.commit()
    except Exception:
        logger.exception("Failed to log request to SQLite database at %s", target_path)
