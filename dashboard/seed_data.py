"""Seed data/gateway.db with ~300 realistic fake rows in requests_log."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import sqlite3

# Resolve paths relative to the repo root so the script works from any directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "shared" / "schema.sql"
DATA_DIR = REPO_ROOT / "data"
DB_PATH = DATA_DIR / "gateway.db"

TOTAL_ROWS = 300

# Realistic prompt/response templates grouped by category.
SAMPLES_BY_CATEGORY = {
    "faq": [
        (
            "How do I reset my account password if I no longer have access to my old email?",
            "Go to the login page, click 'Forgot password', and choose 'Verify with backup phone or recovery code' to update your email and set a new password.",
        ),
        (
            "What is your refund policy for annual enterprise subscriptions?",
            "Annual subscriptions are eligible for a full refund within 14 days of initial purchase. After 14 days, you can cancel anytime to stop future renewals.",
        ),
        (
            "What are the default API rate limits for the Pro tier?",
            "The Pro tier allows up to 600 requests per minute and 100,000 requests per day per workspace API key.",
        ),
        (
            "How can I enable two-factor authentication (2FA) for my team?",
            "Open Settings -> Security -> Two-Factor Authentication and toggle 'Require 2FA for all workspace members'. Each user will be prompted on next login.",
        ),
        (
            "Where can I download PDF invoices for past billing cycles?",
            "Navigate to Billing -> Invoice History in your workspace dashboard and click the download icon next to any paid invoice.",
        ),
        (
            "Which file formats are supported for knowledge base document uploads?",
            "We currently support PDF, DOCX, TXT, Markdown (.md), and CSV files up to 25 MB per file.",
        ),
        (
            "How long do you retain request logs and analytics data?",
            "Standard plans retain request logs for 30 days. Pro retains logs for 90 days, and Enterprise plans support custom retention up to 365 days.",
        ),
        (
            "Does your platform support SAML 2.0 single sign-on?",
            "Yes, SAML 2.0 SSO is included on the Enterprise plan and supports Okta, Azure AD, and Google Workspace.",
        ),
    ],
    "numeric": [
        (
            "Calculate the total invoice amount for 12 seats at $29/month with a 15% annual discount.",
            "12 seats x $29/month = $348/month ($4,176/year). With a 15% annual discount (-$626.40), the total annual invoice is $3,549.60.",
        ),
        (
            "Convert 450,000 input tokens and 120,000 output tokens into estimated cost at $0.15/1M input and $0.60/1M output.",
            "Input cost: 0.45 x $0.15 = $0.0675. Output cost: 0.12 x $0.60 = $0.0720. Total estimated cost: $0.1395.",
        ),
        (
            "If our p95 gateway latency drops from 840 ms to 120 ms across 50,000 daily requests, how many total hours of wait time are saved per day?",
            "Saving 720 ms per request across 50,000 requests equals 36,000 seconds, or exactly 10.0 hours of wait time saved daily.",
        ),
        (
            "What is the compound monthly growth rate if daily active users grew from 2,400 to 5,184 over 4 months?",
            "Using (5184 / 2400)^(1/4) - 1 = (2.16)^0.25 - 1, the compound monthly growth rate is approximately 21.23%.",
        ),
        (
            "How much storage do 2.5 million 1536-dimensional float32 embeddings require before indexing overhead?",
            "2,500,000 x 1,536 x 4 bytes = 15,360,000,000 bytes, which is approximately 14.31 GiB (15.36 GB).",
        ),
        (
            "We budgeted $1,200/month for LLM API calls and spent $780 after caching. What percentage of the budget was saved?",
            "You saved $420 out of $1,200, which is a 35.0% reduction against the monthly budget.",
        ),
        (
            "Convert 18.5 gigabytes per hour into megabits per second (Mbps).",
            "18.5 GB/hr = 148,000 megabits per 3,600 seconds, which equals approximately 41.11 Mbps.",
        ),
    ],
    "action": [
        (
            "Pause the staging webhook integration for billing-events until Monday morning.",
            "Action prepared: staging webhook 'billing-events' has been marked as paused and will not dispatch events until manually resumed.",
        ),
        (
            "Create a new read-only API key named 'analytics-dashboard-prod' with a 90-day expiration.",
            "Created read-only API key 'analytics-dashboard-prod' with scope 'metrics:read' and expiration set to 90 days from today.",
        ),
        (
            "Delete the expired sandbox workspace 'demo-q3-test' and revoke its associated tokens.",
            "Workspace 'demo-q3-test' has been queued for deletion and 3 associated sandbox API tokens have been revoked.",
        ),
        (
            "Invite alex.rivera@acme.io to the engineering workspace with the Developer role.",
            "An invitation has been sent to alex.rivera@acme.io with the 'Developer' role for the engineering workspace.",
        ),
        (
            "Export last month's cache hit metrics as a CSV summary for the finance review.",
            "Generated CSV export 'cache_metrics_last_month.csv' containing 30 daily rows of hit rates, token savings, and model usage.",
        ),
        (
            "Upgrade our workspace plan from Starter to Pro effective immediately.",
            "Plan upgrade to Pro has been staged. Prorated billing for the current cycle will appear on your next invoice.",
        ),
        (
            "Rotate the signing secret for the Stripe payment webhook endpoint.",
            "Rotated webhook signing secret. The previous secret will remain valid for a 24-hour grace period.",
        ),
    ],
    "general": [
        (
            "Explain the difference between exact string caching and semantic vector caching in an LLM gateway.",
            "Exact caching hashes the normalized prompt for instant O(1) lookups on identical queries, whereas semantic caching embeds the prompt into a vector space to match paraphrases with high cosine similarity.",
        ),
        (
            "Draft a concise three-sentence status update for stakeholders about reducing our AI API bill by 42%.",
            "Over the past two weeks, we deployed semantic caching and tiered model routing across our primary AI endpoints. As a result, overall LLM token spend dropped by 42% while average response latency improved from 950 ms to 310 ms. Next week we will complete benchmark validation on edge-case numeric queries.",
        ),
        (
            "Write a clean SQLite query to compute daily cache hit rate from the requests_log table.",
            "SELECT substr(timestamp, 1, 10) AS day, ROUND(100.0 * SUM(CASE WHEN cache_result IN ('exact_hit', 'semantic_hit') THEN 1 ELSE 0 END) / COUNT(*), 2) AS hit_rate_pct FROM requests_log GROUP BY day ORDER BY day;",
        ),
        (
            "Summarize the trade-offs between using a small fast model versus a flagship reasoning model for customer support.",
            "Small models offer lower latency and significantly reduced token costs for routine FAQ and classification tasks, while flagship models excel at multi-step reasoning, nuanced tone, and complex troubleshooting.",
        ),
        (
            "Give me five clear best practices for designing safe cache guards in production AI systems.",
            "1. Detect and compare numeric literals before serving semantic hits. 2. Check action verbs and negation words for intent flips. 3. Enforce strict category-specific similarity thresholds. 4. Log rejected candidates for offline evaluation. 5. Periodically audit false hit rates with labeled benchmarks.",
        ),
        (
            "Compare REST and gRPC for internal microservice communication in a Python backend.",
            "REST uses JSON over HTTP/1.1 or HTTP/2, making it human-readable and easy to debug, while gRPC uses Protocol Buffers over HTTP/2 for lower serialization overhead, strict schemas, and bidirectional streaming.",
        ),
    ],
}

# Realistic rejection explanations grouped by category for rejected_hit rows.
GUARD_REASONS_BY_CATEGORY = {
    "numeric": [
        "Numeric mismatch: different numbers detected in prompt (e.g., quantity or rate changed)",
        "Numeric guard triggered: percentage or currency amount differs from cached entry",
        "Different numerical threshold found between incoming prompt and semantic match",
    ],
    "action": [
        "Action mismatch: different action verb detected (e.g., 'delete' vs 'create')",
        "Intent guard rejected hit: target operation ('pause' vs 'cancel') differs",
        "Action parameter mismatch: different user, environment, or resource name",
    ],
    "faq": [
        "Entity mismatch: prompt references a different plan tier or product feature",
        "Qualifier mismatch: negation or timeframe differs from cached FAQ entry",
    ],
    "general": [
        "Constraint mismatch: requested output format or language differs from cached response",
        "Negation or scope difference detected by Safe Cache Guard",
    ],
}

CATEGORIES = ("faq", "numeric", "action", "general")


def compress_prompt(prompt: str) -> str:
    """Create a realistic shortened version of a prompt."""
    words = prompt.split()
    if len(words) <= 8:
        return prompt
    # Keep key terms by dropping common filler words for a simulated compressed prompt.
    filler = {"the", "a", "an", "for", "of", "to", "in", "on", "my", "our", "and", "with"}
    kept = [w for w in words if w.lower() not in filler]
    return " ".join(kept) if len(kept) >= 4 else " ".join(words[: max(4, len(words) // 2)])


def build_row(cache_result: str, now_utc: datetime) -> tuple:
    """Build one requests_log row adhering strictly to CONTRACT.md and seed rules."""
    # Spread timestamps across the last 14 days.
    offset_seconds = random.randint(0, 14 * 24 * 3600)
    ts = (now_utc - timedelta(seconds=offset_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")

    category = random.choice(CATEGORIES)
    prompt, response = random.choice(SAMPLES_BY_CATEGORY[category])

    if cache_result == "exact_hit":
        prompt_compressed = None
        similarity = None
        guard_reason = None
        model_used = "none"
        input_tokens = 0
        output_tokens = 0
        tokens_saved = random.randint(60, 480)
        latency_ms = random.randint(5, 30)

    elif cache_result == "semantic_hit":
        prompt_compressed = None
        similarity = round(random.uniform(0.85, 0.99), 4)
        guard_reason = None
        model_used = "none"
        input_tokens = 0
        output_tokens = 0
        tokens_saved = random.randint(80, 520)
        latency_ms = random.randint(30, 120)

    elif cache_result == "rejected_hit":
        prompt_compressed = compress_prompt(prompt)
        similarity = round(random.uniform(0.80, 0.95), 4)
        guard_reason = random.choice(GUARD_REASONS_BY_CATEGORY[category])
        model_used = random.choices(["small", "flagship"], weights=[0.65, 0.35], k=1)[0]
        if model_used == "small":
            input_tokens = random.randint(35, 190)
            output_tokens = random.randint(45, 220)
            latency_ms = random.randint(240, 820)
        else:
            input_tokens = random.randint(180, 750)
            output_tokens = random.randint(240, 1050)
            latency_ms = random.randint(950, 2700)
        tokens_saved = random.randint(5, 45)

    elif cache_result == "miss":
        prompt_compressed = compress_prompt(prompt) if random.random() < 0.75 else None
        similarity = None
        guard_reason = None
        model_used = random.choices(["small", "flagship"], weights=[0.65, 0.35], k=1)[0]
        if model_used == "small":
            input_tokens = random.randint(30, 180)
            output_tokens = random.randint(40, 210)
            latency_ms = random.randint(180, 750)
        else:
            # Flagship consistently uses more tokens and has higher latency.
            input_tokens = random.randint(200, 850)
            output_tokens = random.randint(260, 1200)
            latency_ms = random.randint(900, 2900)
        tokens_saved = random.randint(8, 55) if prompt_compressed is not None else 0

    else:
        raise ValueError(f"Unsupported cache_result: {cache_result}")

    # Benchmark scripts populate was_false_hit; gateway/seed leaves it NULL.
    was_false_hit = None

    return (
        ts,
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
        was_false_hit,
    )


def print_summary(conn: sqlite3.Connection) -> None:
    """Query the seeded database and print total rows plus grouped counts."""
    total = conn.execute("SELECT COUNT(*) FROM requests_log;").fetchone()[0]
    print(f"Seeded database: {DB_PATH}")
    print(f"Total rows: {total}")

    for column in ("cache_result", "category", "model_used"):
        print(f"\nCounts by {column}:")
        rows = conn.execute(
            f"SELECT {column}, COUNT(*) FROM requests_log GROUP BY {column} ORDER BY COUNT(*) DESC;"
        ).fetchall()
        for value, count in rows:
            print(f"  {value}: {count}")


def main() -> None:
    """Initialize schema, clear old rows, insert ~300 rows, and print summary."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    # Build the exact target mix (~25% exact_hit, ~25% semantic_hit, ~10% rejected_hit, ~40% miss).
    cache_results = (
        ["exact_hit"] * 75
        + ["semantic_hit"] * 75
        + ["rejected_hit"] * 30
        + ["miss"] * 120
    )
    assert len(cache_results) == TOTAL_ROWS
    random.shuffle(cache_results)

    now_utc = datetime.now(timezone.utc)
    rows = [build_row(cr, now_utc) for cr in cache_results]

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(schema_sql)
        conn.execute("DELETE FROM requests_log;")
        conn.executemany(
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
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        conn.commit()
        print_summary(conn)


if __name__ == "__main__":
    main()
