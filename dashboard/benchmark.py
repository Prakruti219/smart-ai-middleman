"""Benchmark script to measure cache reuse accuracy and false hit rate."""

import argparse
import os
from pathlib import Path
import sqlite3
import sys
import time
from urllib.parse import urlsplit

import requests

# Resolve data/gateway.db relative to the repo root so it works from any directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "gateway.db"

DEFAULT_GATEWAY_URL = "http://localhost:8000/v1/chat"
HIT_RESULTS = ("exact_hit", "semantic_hit")
NON_HIT_RESULTS = ("miss", "rejected_hit")
CALL_DELAY_SECONDS = 0.5

# (seed_prompt, variant_prompt, should_reuse)
# 30 pairs: 15 should_reuse=True (paraphrases), 15 should_reuse=False (changed number/action/tier/negation)
# covering faq, numeric, action, and general prompts.
BENCHMARK_PAIRS = [
    # --- FAQ (4 True, 4 False) ---
    (
        "How do I reset my account password?",
        "I forgot my password, how can I reset it?",
        True,
    ),
    (
        "Where can I download PDF invoices for past billing cycles?",
        "How do I get PDF copies of my previous invoices?",
        True,
    ),
    (
        "Which file formats are supported for document uploads?",
        "What file types can I upload to the knowledge base?",
        True,
    ),
    (
        "How long do you retain request logs in the dashboard?",
        "What is the retention period for stored request logs?",
        True,
    ),
    (
        "What are the API rate limits for the Pro plan?",
        "What are the API rate limits for the Enterprise plan?",
        False,
    ),
    (
        "Does the Starter plan include SAML single sign-on?",
        "Does the Enterprise plan include SAML single sign-on?",
        False,
    ),
    (
        "Can I get a full refund within 14 days of purchase?",
        "Can I get a full refund after 14 days without contacting support?",
        False,
    ),
    (
        "Which file formats are supported for document uploads?",
        "Which file formats are NOT supported for document uploads?",
        False,
    ),
    # --- Numeric (4 True, 4 False) ---
    (
        "Convert 18.5 GB/hour to Mbps.",
        "How many Mbps is 18.5 gigabytes per hour?",
        True,
    ),
    (
        "Calculate the total cost of 12 seats at $29 per month.",
        "What is the monthly price for 12 user seats at $29 each?",
        True,
    ),
    (
        "What is 15% of 400?",
        "Compute fifteen percent of 400.",
        True,
    ),
    (
        "How many bytes are in 2.5 million 1536-dimensional float32 vectors?",
        "Calculate total byte size for 2,500,000 float32 embeddings of dimension 1536.",
        True,
    ),
    (
        "Convert 18.5 GB/hour to Mbps.",
        "Convert 28.5 GB/hour to Mbps.",
        False,
    ),
    (
        "Calculate the total cost of 12 seats at $29 per month.",
        "Calculate the total cost of 24 seats at $29 per month.",
        False,
    ),
    (
        "What is 15% of 400?",
        "What is 20% of 400?",
        False,
    ),
    (
        "We budgeted $1,200 and spent $780. What percent was saved?",
        "We budgeted $1,500 and spent $780. What percent was saved?",
        False,
    ),
    # --- Action (3 True, 4 False) ---
    (
        "Pause my subscription until next month.",
        "Temporarily pause my subscription for one month.",
        True,
    ),
    (
        "Create a read-only API key named analytics-prod.",
        "Generate a new read-only API key called analytics-prod.",
        True,
    ),
    (
        "Export last month's cache metrics as a CSV file.",
        "Download a CSV report of last month's cache metrics.",
        True,
    ),
    (
        "Pause my subscription until next month.",
        "Cancel my subscription immediately.",
        False,
    ),
    (
        "Create a read-only API key named staging-key.",
        "Delete the API key named staging-key.",
        False,
    ),
    (
        "Enable two-factor authentication for my workspace.",
        "Disable two-factor authentication for my workspace.",
        False,
    ),
    (
        "Upgrade our workspace plan from Starter to Pro.",
        "Downgrade our workspace plan from Pro to Starter.",
        False,
    ),
    # --- General (4 True, 3 False) ---
    (
        "Explain the difference between REST and gRPC.",
        "How does gRPC differ from REST?",
        True,
    ),
    (
        "Summarize the trade-offs between small and flagship LLM models.",
        "What are the pros and cons of small models versus flagship models?",
        True,
    ),
    (
        "Explain what cosine similarity measures in vector search.",
        "What does cosine similarity represent when comparing text embeddings?",
        True,
    ),
    (
        "Write a SQLite query to count rows grouped by cache_result.",
        "Give me a SQLite query that counts requests per cache_result.",
        True,
    ),
    (
        "Write a Python function to parse JSON with error handling.",
        "Write a Python function to parse JSON without any error handling.",
        False,
    ),
    (
        "List the main benefits of semantic caching.",
        "List the main risks and drawbacks of semantic caching.",
        False,
    ),
    (
        "Give me 3 best practices for SQLite indexing.",
        "Give me 8 best practices for SQLite indexing.",
        False,
    ),
]


def get_gateway_urls() -> tuple[str, str]:
    """Read GATEWAY_URL from env and return (chat_url, health_url)."""
    raw_url = os.environ.get("GATEWAY_URL", DEFAULT_GATEWAY_URL).strip()
    if not raw_url:
        raw_url = DEFAULT_GATEWAY_URL

    chat_url = raw_url if raw_url.endswith("/v1/chat") else f"{raw_url.rstrip('/')}/v1/chat"
    parts = urlsplit(chat_url)
    health_url = f"{parts.scheme}://{parts.netloc}/health"
    return chat_url, health_url


def check_gateway_health(health_url: str) -> bool:
    """Return True if GET /health responds with 200 OK, otherwise False."""
    try:
        res = requests.get(health_url, timeout=5)
        res.raise_for_status()
        return True
    except requests.exceptions.RequestException:
        return False


def post_prompt(chat_url: str, prompt: str) -> dict:
    """Send a prompt to POST /v1/chat and return the parsed JSON response."""
    res = requests.post(chat_url, json={"prompt": prompt}, timeout=180)
    res.raise_for_status()
    return res.json()


def update_false_hit_flag(
    conn: sqlite3.Connection, variant_prompt: str, cache_result: str, was_false_hit: int
) -> bool:
    """Update was_false_hit on the newest matching requests_log row; return True if updated."""
    row = conn.execute(
        """
        SELECT id
        FROM requests_log
        WHERE prompt = ? AND cache_result = ?
        ORDER BY id DESC
        LIMIT 1;
        """,
        (variant_prompt, cache_result),
    ).fetchone()
    if row is None:
        return False

    conn.execute(
        "UPDATE requests_log SET was_false_hit = ? WHERE id = ?;",
        (was_false_hit, row[0]),
    )
    conn.commit()
    return True


def run_dry_run() -> None:
    """Print pair counts and True/False split without making any network calls."""
    total = len(BENCHMARK_PAIRS)
    true_count = sum(1 for _, _, should_reuse in BENCHMARK_PAIRS if should_reuse)
    false_count = total - true_count
    print("=== Benchmark Dry Run ===")
    print(f"Total pairs         : {total}")
    print(f"should_reuse = True : {true_count}")
    print(f"should_reuse = False: {false_count}")
    print("No network calls were made. Pass --live to run against the gateway.")


def run_live() -> None:
    """Run all pairs against the live gateway, update was_false_hit, and print summary."""
    chat_url, health_url = get_gateway_urls()

    print(
        f"Warning: Running {len(BENCHMARK_PAIRS)} pairs ({len(BENCHMARK_PAIRS) * 2} requests) "
        f"against {chat_url} may incur real LLM API costs on cache misses."
    )
    confirm = input('Type "yes" to continue: ')
    if confirm.strip().lower() != "yes":
        print("Benchmark cancelled.")
        return

    if not check_gateway_health(health_url):
        print(
            f"Gateway is not reachable at {health_url}. "
            "Start the gateway service and try again."
        )
        sys.exit(1)

    if not DB_PATH.exists():
        print(
            f"Warning: {DB_PATH} does not exist yet. "
            "The gateway should create it when logging requests."
        )

    pairs_run = 0
    total_hits = 0
    false_hits = 0
    correct_rejections = 0
    missed_opportunities = 0

    conn = sqlite3.connect(DB_PATH) if DB_PATH.exists() else None
    try:
        for idx, (seed_prompt, variant_prompt, should_reuse) in enumerate(
            BENCHMARK_PAIRS, start=1
        ):
            try:
                post_prompt(chat_url, seed_prompt)
                time.sleep(CALL_DELAY_SECONDS)

                variant_data = post_prompt(chat_url, variant_prompt)
            except requests.exceptions.RequestException as exc:
                print(f"[{idx}/{len(BENCHMARK_PAIRS)}] Request failed: {exc}")
                break

            cache_result = str(variant_data.get("cache_result", "miss"))
            pairs_run += 1
            is_hit = cache_result in HIT_RESULTS

            if is_hit:
                total_hits += 1
                is_false_hit = not should_reuse
                if is_false_hit:
                    false_hits += 1
                flag_value = 1 if is_false_hit else 0

                # Open DB lazily if the gateway created it on the first call.
                if conn is None and DB_PATH.exists():
                    conn = sqlite3.connect(DB_PATH)
                if conn is not None:
                    updated = update_false_hit_flag(
                        conn, variant_prompt, cache_result, flag_value
                    )
                    if not updated:
                        print(
                            f"  Note: no matching requests_log row found for variant #{idx}."
                        )
            elif cache_result in NON_HIT_RESULTS:
                # Leave was_false_hit as NULL for miss and rejected_hit rows.
                if not should_reuse:
                    correct_rejections += 1
                else:
                    missed_opportunities += 1

            print(
                f"[{idx}/{len(BENCHMARK_PAIRS)}] should_reuse={should_reuse} "
                f"-> {cache_result}"
            )
            time.sleep(CALL_DELAY_SECONDS)
    finally:
        if conn is not None:
            conn.close()

    false_hit_rate = (false_hits / total_hits) if total_hits > 0 else 0.0

    print("\n=== Benchmark Summary ===")
    print(f"Pairs run           : {pairs_run}")
    print(f"Total hits          : {total_hits}")
    print(f"False hits          : {false_hits}")
    print(f"False hit rate      : {false_hit_rate:.2%} ({false_hits}/{total_hits})")
    print(f"Correct rejections  : {correct_rejections}")
    print(f"Missed opportunities: {missed_opportunities}")


def parse_args() -> argparse.Namespace:
    """Parse CLI mode flags (--dry-run default, or --live)."""
    parser = argparse.ArgumentParser(
        description="Benchmark Smart AI Middleman cache reuse and false hit rate."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print pair count and True/False split without making network calls (default).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Run pairs against the live gateway and update was_false_hit in data/gateway.db.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for dry-run or live benchmark execution."""
    args = parse_args()
    if args.live:
        run_live()
    else:
        run_dry_run()


if __name__ == "__main__":
    main()
