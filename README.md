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

## Dashboard & Analytics (dashboard/)

Streamlit dashboard, cost calculation and benchmark scripts (Student 2).

### Files
- `seed_data.py`: creates `data/gateway.db` and fills it with 300 fake rows for testing.
- `cost_engine.py`: converts token counts to USD per model tier and calculates estimated savings (priced at the flagship input price).
- `app.py`: Streamlit app with three tabs: Overview (metrics, charts, Safe Cache Guard rejections, benchmark accuracy), Recommendations (rule-based waste tips) and Test Console (sends prompts to the gateway).
- `benchmark.py`: sends 30 test pairs to the gateway and fills `was_false_hit` to measure wrong cache reuse.

### Run the dashboard
    pip install -r dashboard/requirements.txt
    python -m streamlit run dashboard/app.py

### Run the benchmark
Start the gateway first (`uvicorn gateway.main:app --port 8000`), then:
    python dashboard/benchmark.py --dry-run   (no network calls)
    python dashboard/benchmark.py --live      (costs real API money)

### Benchmark result
30 pairs, 7 hits, 0 false hits, 15 correct rejections, 8 missed opportunities.

Note: `seed_data.py` deletes all existing rows, so never run it after a live benchmark.