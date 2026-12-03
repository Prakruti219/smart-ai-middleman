"""
Central configuration for the Gateway service.
Loads environment variables from .env and stores model names, paths,
and per-category similarity thresholds in one place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root directory (parent of gateway/) and load .env file
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Gemini API key (loaded from .env, never hardcoded)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# Gemini model names for the two contract tiers ('small' and 'flagship')
# Defined in one place here (and optionally overridable via .env)
SMALL_MODEL_NAME: str = os.getenv("SMALL_MODEL_NAME", "gemini-3.5-flash-lite")
FLAGSHIP_MODEL_NAME: str = os.getenv("FLAGSHIP_MODEL_NAME", "gemini-3.5-flash")
SMALL_MODEL: str = SMALL_MODEL_NAME
FLAGSHIP_MODEL: str = FLAGSHIP_MODEL_NAME

MODEL_TIERS: dict[str, str] = {
    "small": SMALL_MODEL_NAME,
    "flagship": FLAGSHIP_MODEL_NAME,
}

# Storage paths (shared/schema.sql and runtime data/ directory)
SQLITE_DB_PATH: Path = ROOT_DIR / os.getenv("SQLITE_DB_PATH", "data/gateway.db")
DB_PATH: Path = SQLITE_DB_PATH
SCHEMA_SQL_PATH: Path = ROOT_DIR / "shared" / "schema.sql"
CHROMA_PERSIST_DIR: Path = ROOT_DIR / os.getenv("CHROMA_PERSIST_DIR", "data/chroma")

# Embedding model name (used in Step 4)
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"

# Cosine similarity threshold (Step 4 starts with 0.80 for everything)
SIMILARITY_THRESHOLD: float = 0.80

# Per-category cosine similarity thresholds (start with 0.80 for everything in Step 4)
CATEGORY_THRESHOLDS: dict[str, float] = {
    "faq": 0.80,
    "general": 0.80,
    "numeric": 0.80,
    "action": 0.80,
}

# Step 6: Complexity router configuration (word limit and signal keyword lists)
ROUTER_WORD_COUNT_LIMIT: int = 60

ROUTER_REASONING_KEYWORDS: tuple[str, ...] = (
    "explain why",
    "analyze",
    "compare",
    "design",
    "architecture",
    "step by step",
    "prove",
    "debug",
    "optimize",
    "trade-offs",
    "tradeoffs",
    "write code",
    "implement",
)

ROUTER_CODE_SIGNALS: tuple[str, ...] = (
    "```",
    "def ",
    "class ",
    "select ",
    "traceback (most recent call last)",
)

ROUTER_SIMPLE_KEYWORDS: tuple[str, ...] = (
    "what is",
    "who is",
    "define",
    "capital of",
    "translate",
)

# Step 48: Safe Cache Guard opposite-meaning word pairs and plan names
OPPOSITE_WORD_PAIRS: tuple[tuple[str, str], ...] = (
    ("enable", "disable"),
    ("pause", "cancel"),
    ("upgrade", "downgrade"),
    ("create", "delete"),
    ("add", "remove"),
    ("increase", "decrease"),
    ("start", "stop"),
    ("open", "close"),
    ("allow", "block"),
    ("benefits", "risks"),
    ("benefits", "drawbacks"),
)

PLAN_NAMES: tuple[str, ...] = (
    "starter",
    "pro",
    "enterprise",
    "free",
    "basic",
    "premium",
    "team",
)
