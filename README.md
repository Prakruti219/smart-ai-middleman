# smart-ai-middleman

LLM gateway with verified semantic cache, Safe Cache Guard, tiered model routing, and real-time analytics dashboard.

## Monorepo Structure

```text
smart-ai-middleman/
├── gateway/              # Python FastAPI proxy (owned by Student 1)
│   └── requirements.txt
├── dashboard/            # Streamlit + analytics + benchmarks (owned by Student 2)
│   └── requirements.txt
├── shared/
│   └── schema.sql        # Shared SQLite schema (requests_log)
├── data/                 # Runtime storage (gitignored: gateway.db, chroma store)
├── CONTRACT.md           # Shared API & DB contract between Student 1 and Student 2
├── README.md
├── .gitignore
└── .env.example
```

## Prerequisites

- **Python 3.11+**

## Setup

1. Copy `.env.example` to `.env` and fill in your configuration:
   ```bash
   cp .env.example .env
   ```

2. Initialize the SQLite database (optional manual step; services should ensure schema initialization on startup using `shared/schema.sql`):
   ```bash
   sqlite3 data/gateway.db < shared/schema.sql
   ```

3. Install dependencies per component:
   - **Gateway (Student 1):**
     ```bash
     pip install -r gateway/requirements.txt
     ```
   - **Dashboard (Student 2):**
     ```bash
     pip install -r dashboard/requirements.txt
     ```

## Architecture & Collaboration Rules

See [`CONTRACT.md`](CONTRACT.md) for the full specification:
- **Gateway (`gateway/`)** handles `POST /v1/chat` and `GET /health`, writing raw token counts and model tiers (`small` | `flagship` | `none`) to `data/gateway.db`.
- **Dashboard (`dashboard/`)** reads `data/gateway.db` and computes monetary costs (price per token per model tier), analytics, and benchmark evaluations (`was_false_hit`).
- Neither side modifies `shared/schema.sql` without updating `CONTRACT.md` and notifying the other owner.
