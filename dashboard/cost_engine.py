"""Cost and savings calculation engine for Smart AI Middleman analytics."""

from pathlib import Path
import sqlite3
import pandas as pd

# Resolve default database path relative to the repo root so it works from any directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "gateway.db"

# Prices in USD per 1 million tokens (placeholder values; edit as needed).
PRICES = {
    "small": {"input": 0.15, "output": 0.60},
    "flagship": {"input": 2.50, "output": 10.00},
    "none": {"input": 0.0, "output": 0.0},
}

# Baseline price (USD per 1M tokens) representing what would have been paid without caching.
SAVINGS_BASELINE_USD_PER_1M = PRICES["flagship"]["input"]

CACHE_HIT_RESULTS = ("exact_hit", "semantic_hit")


def calculate_cost(model_used: str, input_tokens: int, output_tokens: int) -> float:
    """Return the request cost in USD for a given model tier and token counts."""
    if model_used not in PRICES:
        raise ValueError(f"Unknown model tier: {model_used!r}")

    tier_prices = PRICES[model_used]
    input_cost = (input_tokens / 1_000_000) * tier_prices["input"]
    output_cost = (output_tokens / 1_000_000) * tier_prices["output"]
    return float(input_cost + output_cost)


def calculate_savings(tokens_saved: int) -> float:
    """Return estimated money saved in USD using the flagship input price baseline."""
    return float((tokens_saved / 1_000_000) * SAVINGS_BASELINE_USD_PER_1M)


def load_requests(db_path: str | Path | None = None) -> pd.DataFrame:
    """Load requests_log from SQLite into a DataFrame with cost_usd and savings_usd columns."""
    resolved_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    with sqlite3.connect(resolved_path) as conn:
        df = pd.read_sql_query("SELECT * FROM requests_log;", conn)

    if df.empty:
        df["cost_usd"] = pd.Series(dtype=float)
        df["savings_usd"] = pd.Series(dtype=float)
        return df

    df["cost_usd"] = df.apply(
        lambda row: calculate_cost(
            row["model_used"], int(row["input_tokens"]), int(row["output_tokens"])
        ),
        axis=1,
    )
    df["savings_usd"] = df["tokens_saved"].apply(lambda t: calculate_savings(int(t)))
    return df


def summarize_requests(
    df: pd.DataFrame | None = None, db_path: str | Path | None = None
) -> dict:
    """Compute overall request, cache hit rate, cost, savings, and latency metrics."""
    if df is None:
        df = load_requests(db_path=db_path)

    total_requests = int(len(df))
    if total_requests == 0:
        return {
            "total_requests": 0,
            "cache_hit_rate": 0.0,
            "total_cost_usd": 0.0,
            "total_savings_usd": 0.0,
            "avg_latency_ms_by_cache_result": {},
        }

    hit_count = int(df["cache_result"].isin(CACHE_HIT_RESULTS).sum())
    cache_hit_rate = float(hit_count / total_requests)
    total_cost_usd = float(df["cost_usd"].sum())
    total_savings_usd = float(df["savings_usd"].sum())

    avg_latency_series = df.groupby("cache_result")["latency_ms"].mean()
    avg_latency_by_cache_result = {
        str(k): round(float(v), 2) for k, v in avg_latency_series.items()
    }

    return {
        "total_requests": total_requests,
        "cache_hit_rate": cache_hit_rate,
        "total_cost_usd": total_cost_usd,
        "total_savings_usd": total_savings_usd,
        "avg_latency_ms_by_cache_result": avg_latency_by_cache_result,
    }


if __name__ == "__main__":
    summary = summarize_requests()
    print("=== Gateway Cost & Savings Summary ===")
    print(f"Total requests : {summary['total_requests']}")
    print(f"Cache hit rate : {summary['cache_hit_rate']:.2%}")
    print(f"Total cost     : ${summary['total_cost_usd']:.6f}")
    print(f"Total savings  : ${summary['total_savings_usd']:.6f}")
    print("Average latency (ms) by cache_result:")
    for cache_result, avg_ms in summary["avg_latency_ms_by_cache_result"].items():
        print(f"  {cache_result}: {avg_ms:.2f} ms")
