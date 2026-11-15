-- SQLite schema for smart-ai-middleman
-- Shared between gateway/ (Student 1) and dashboard/ (Student 2).
-- Do not modify without updating CONTRACT.md and notifying the other owner.

CREATE TABLE IF NOT EXISTS requests_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,            -- ISO 8601 (e.g. '2026-11-16T00:57:35Z')
    prompt TEXT NOT NULL,
    prompt_compressed TEXT,
    response TEXT,
    cache_result TEXT NOT NULL CHECK (cache_result IN ('exact_hit', 'semantic_hit', 'rejected_hit', 'miss')),
    similarity REAL NULL,
    guard_reason TEXT NULL,             -- why Safe Cache Guard rejected a hit
    category TEXT NOT NULL CHECK (category IN ('faq', 'numeric', 'action', 'general')),
    model_used TEXT NOT NULL CHECK (model_used IN ('small', 'flagship', 'none')),
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    tokens_saved INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    was_false_hit INTEGER NULL CHECK (was_false_hit IN (0, 1)) -- 0/1, filled only by benchmark scripts
);
