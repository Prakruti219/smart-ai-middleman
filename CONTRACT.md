# System Contract (`CONTRACT.md`)

This document defines the shared interface and database contract between **Gateway** (`gateway/`, owned by Student 1) and **Dashboard & Analytics** (`dashboard/`, owned by Student 2).

> **Rule:** Both components read/write `data/gateway.db`. **Neither owner may change `shared/schema.sql` or the API payloads below without updating `CONTRACT.md` and notifying the other person.**

---

## 1. Ownership & Responsibilities

| Directory / Path | Owner | Responsibility |
| :--- | :--- | :--- |
| `gateway/` | Student 1 | Python FastAPI proxy, prompt compression, exact + semantic caching (Chroma), Safe Cache Guard, model routing, and logging raw metrics to `data/gateway.db`. |
| `dashboard/` | Student 2 | Streamlit UI, analytics, benchmark scripts (`was_false_hit` evaluation), and **cost calculation** (price per token per model tier). |
| `shared/schema.sql` | Shared | Canonical SQLite DDL for `data/gateway.db`. |
| `data/` | Shared (Runtime) | Gitignored runtime directory holding `data/gateway.db` and the Chroma vector store. |

### Separation of Concerns: Token Counts vs. Cost Calculation
- **Gateway (`gateway/`)** only writes **raw token counts** (`input_tokens`, `output_tokens`, `tokens_saved`) and the **model tier** (`model_used`: `'small' | 'flagship' | 'none'`) to `data/gateway.db`.
- **Dashboard (`dashboard/`)** owns all **cost calculation logic** (mapping `model_used` and token counts to price per token per model tier).

---

## 2. HTTP API Contract (Gateway)

### `POST /v1/chat`

Processes a user prompt through the cache, guard, and LLM router.

#### Request Body (`application/json`)
```json
{
  "prompt": "string"
}
```

#### Response Body (`200 OK`, `application/json`)
```json
{
  "response": "string",
  "cache_result": "exact_hit | semantic_hit | rejected_hit | miss",
  "model_used": "small | flagship | none",
  "latency_ms": 0,
  "input_tokens": 0,
  "output_tokens": 0,
  "tokens_saved": 0
}
```

---

### `GET /health`

Health check endpoint for the gateway service.

#### Response Body (`200 OK`, `application/json`)
```json
{
  "status": "ok"
}
```

---

## 3. Database Contract (`data/gateway.db`)

Defined in [`shared/schema.sql`](shared/schema.sql).

### Table: `requests_log`

| Column | Type | Nullable | Allowed Values / Description |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique row identifier. |
| `timestamp` | `TEXT` | No | ISO 8601 timestamp string (e.g., `2026-11-16T00:57:35Z`). |
| `prompt` | `TEXT` | No | Original incoming user prompt. |
| `prompt_compressed` | `TEXT` | Yes | Compressed prompt sent to the LLM (or `NULL` on cache hit / if uncompressed). |
| `response` | `TEXT` | Yes | Response text returned to the caller. |
| `cache_result` | `TEXT` | No | `'exact_hit'` \| `'semantic_hit'` \| `'rejected_hit'` \| `'miss'` |
| `similarity` | `REAL` | Yes (`NULL`) | Cosine/vector similarity score for semantic lookups (`NULL` on exact hit or when not applicable). |
| `guard_reason` | `TEXT` | Yes (`NULL`) | Explanation of why Safe Cache Guard rejected a candidate semantic hit (`NULL` unless `cache_result = 'rejected_hit'`). |
| `category` | `TEXT` | No | `'faq'` \| `'numeric'` \| `'action'` \| `'general'` |
| `model_used` | `TEXT` | No | `'small'` \| `'flagship'` \| `'none'` (`'none'` when served from cache). |
| `input_tokens` | `INTEGER` | No | Raw input tokens billed for this request (`0` on cache hit). |
| `output_tokens` | `INTEGER` | No | Raw output tokens billed for this request (`0` on cache hit). |
| `tokens_saved` | `INTEGER` | No | Raw tokens saved via caching and/or prompt compression. |
| `latency_ms` | `INTEGER` | No | End-to-end request latency in milliseconds. |
| `was_false_hit` | `INTEGER` | Yes (`NULL`) | `0` or `1`. Left `NULL` by the gateway; populated **only** by benchmark scripts. |
