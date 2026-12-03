"""Streamlit analytics and test console for Smart AI Middleman."""

from pathlib import Path
import sqlite3
import sys

import requests
import streamlit as st

# Ensure dashboard/ is importable regardless of the working directory used to launch Streamlit.
DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from cost_engine import (  # noqa: E402
    DEFAULT_DB_PATH,
    calculate_cost,
    load_requests,
    summarize_requests,
)

GATEWAY_CHAT_URL = "http://localhost:8000/v1/chat"
LOW_TOKEN_MISS_THRESHOLD = 650
REPEAT_PROMPT_MIN_COUNT = 3


def safe_load_data():
    """Load request logs from SQLite, returning None if the DB or table is not ready."""
    if not DEFAULT_DB_PATH.exists():
        return None
    try:
        return load_requests()
    except (sqlite3.Error, Exception):
        return None


def render_overview_tab(df) -> None:
    """Render metric cards, breakdown charts, and the rejected_hit inspection table."""
    summary = summarize_requests(df=df)
    avg_latency_ms = float(df["latency_ms"].mean()) if not df.empty else 0.0

    # Top KPI metric cards.
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Requests", f"{summary['total_requests']:,}")
    col2.metric("Cache Hit Rate", f"{summary['cache_hit_rate']:.1%}")
    col3.metric("Total Cost (USD)", f"${summary['total_cost_usd']:.4f}")
    col4.metric("Estimated Savings (USD)", f"${summary['total_savings_usd']:.4f}")
    col5.metric("Avg Latency", f"{avg_latency_ms:.1f} ms")

    st.divider()

    # Bar charts: cache_result counts, avg latency by cache_result, and cost by model_used.
    chart_col1, chart_col2, chart_col3 = st.columns(3)

    with chart_col1:
        st.subheader("Requests by Cache Result")
        cache_counts = df["cache_result"].value_counts().rename("Requests")
        st.bar_chart(cache_counts)

    with chart_col2:
        st.subheader("Avg Latency by Cache Result (ms)")
        latency_by_cache = (
            df.groupby("cache_result")["latency_ms"]
            .mean()
            .round(2)
            .rename("Avg Latency (ms)")
        )
        st.bar_chart(latency_by_cache)

    with chart_col3:
        st.subheader("Total Cost by Model (USD)")
        cost_by_model = (
            df.groupby("model_used")["cost_usd"]
            .sum()
            .rename("Cost (USD)")
        )
        st.bar_chart(cost_by_model)

    st.divider()

    # Table of rejected_hit rows so operators can inspect Safe Cache Guard behavior.
    st.subheader("Safe Cache Guard Rejections (rejected_hit)")
    rejected_df = df[df["cache_result"] == "rejected_hit"][
        ["prompt", "similarity", "guard_reason"]
    ].copy()
    if rejected_df.empty:
        st.info("No rejected_hit entries recorded yet.")
    else:
        st.dataframe(rejected_df, use_container_width=True, hide_index=True)

    st.divider()

    # Benchmark evaluation metrics populated by dashboard/benchmark.py.
    st.subheader("Benchmark: Safe Cache Guard Accuracy")
    checked_df = df[df["was_false_hit"].notna()]
    if checked_df.empty:
        st.info(
            "No benchmark evaluation data yet (`was_false_hit` is empty). "
            "Run `python dashboard/benchmark.py --live` to evaluate Safe Cache Guard accuracy."
        )
    else:
        hits_checked = int(len(checked_df))
        false_hits = int((checked_df["was_false_hit"] == 1).sum())
        false_hit_rate = false_hits / hits_checked if hits_checked > 0 else 0.0

        b1, b2, b3 = st.columns(3)
        b1.metric("Hits Checked", f"{hits_checked:,}")
        b2.metric("False Hits", f"{false_hits:,}")
        b3.metric("False Hit Rate", f"{false_hit_rate:.1%}")


def render_recommendations_tab(df) -> None:
    """Compute and display simple rule-based waste reduction tips from logged traffic."""
    st.subheader("Rule-Based Optimization Tips")
    total_requests = len(df)

    # Rule 1: Prompts that repeat frequently across the log (especially with uncached misses).
    prompt_stats = (
        df.groupby("prompt")
        .agg(
            total_count=("id", "count"),
            miss_count=("cache_result", lambda s: int((s == "miss").sum())),
            total_cost=("cost_usd", "sum"),
        )
        .reset_index()
    )
    repeated = prompt_stats[
        prompt_stats["total_count"] >= REPEAT_PROMPT_MIN_COUNT
    ].sort_values(by=["miss_count", "total_count"], ascending=False)

    st.markdown("#### 1. Frequently Repeated Prompts")
    if repeated.empty:
        st.info(
            f"No prompts appeared {REPEAT_PROMPT_MIN_COUNT}+ times in the current log."
        )
    else:
        repeated_with_misses = repeated[repeated["miss_count"] > 0]
        total_repeat_misses = int(repeated_with_misses["miss_count"].sum())
        repeat_miss_cost = float(repeated_with_misses["total_cost"].sum())
        st.write(
            f"- **{len(repeated)}** distinct prompts appeared at least **{REPEAT_PROMPT_MIN_COUNT}** times "
            f"(accounting for **{total_repeat_misses}** uncached misses and **${repeat_miss_cost:.4f}** in LLM spend)."
        )
        st.write(
            "Consider normalizing whitespace/casing or tuning semantic similarity thresholds so repeated queries hit cache."
        )
        st.dataframe(
            repeated[["prompt", "total_count", "miss_count", "total_cost"]].head(5),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # Rule 2: Flagship-model misses with low token counts that a small model could handle.
    st.markdown("#### 2. Low-Token Flagship Misses (Routing Opportunity)")
    flagship_misses = df[
        (df["cache_result"] == "miss") & (df["model_used"] == "flagship")
    ].copy()
    flagship_misses["total_tokens"] = (
        flagship_misses["input_tokens"] + flagship_misses["output_tokens"]
    )
    low_token_flagship = flagship_misses[
        flagship_misses["total_tokens"] <= LOW_TOKEN_MISS_THRESHOLD
    ]

    if low_token_flagship.empty:
        st.info(
            f"No flagship misses had <= {LOW_TOKEN_MISS_THRESHOLD} total tokens."
        )
    else:
        actual_cost = float(low_token_flagship["cost_usd"].sum())
        small_equivalent_cost = float(
            low_token_flagship.apply(
                lambda r: calculate_cost(
                    "small", int(r["input_tokens"]), int(r["output_tokens"])
                ),
                axis=1,
            ).sum()
        )
        potential_savings = max(0.0, actual_cost - small_equivalent_cost)
        pct_of_flagship = (
            len(low_token_flagship) / len(flagship_misses)
            if len(flagship_misses) > 0
            else 0.0
        )
        st.write(
            f"- **{len(low_token_flagship)}** of **{len(flagship_misses)}** flagship misses "
            f"(**{pct_of_flagship:.1%}**) used **<= {LOW_TOKEN_MISS_THRESHOLD}** total tokens."
        )
        st.write(
            f"- Those calls cost **${actual_cost:.4f}** on flagship vs. an estimated **${small_equivalent_cost:.4f}** "
            f"on small (potential savings: **${potential_savings:.4f}**)."
        )

    st.divider()

    # Rule 3: Share of rejected hits from Safe Cache Guard.
    st.markdown("#### 3. Safe Cache Guard Rejection Share")
    rejected = df[df["cache_result"] == "rejected_hit"]
    semantic_candidates = df[
        df["cache_result"].isin(["semantic_hit", "rejected_hit"])
    ]
    rejected_count = len(rejected)
    rejected_share_all = rejected_count / total_requests if total_requests else 0.0
    rejected_share_candidates = (
        rejected_count / len(semantic_candidates) if len(semantic_candidates) else 0.0
    )
    rejected_cost = float(rejected["cost_usd"].sum())

    st.write(
        f"- **{rejected_count}** of **{total_requests}** total requests (**{rejected_share_all:.1%}**) "
        f"were rejected by Safe Cache Guard (**{rejected_share_candidates:.1%}** of semantic cache candidates)."
    )
    st.write(
        f"- Fallback LLM calls for these rejected hits cost **${rejected_cost:.4f}**."
    )
    if not rejected.empty:
        top_reasons = (
            rejected["guard_reason"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("guard_reason")
            .reset_index(name="count")
        )
        st.dataframe(top_reasons, use_container_width=True, hide_index=True)


def render_test_console_tab() -> None:
    """Render an interactive prompt box that sends POST /v1/chat requests to the gateway."""
    st.subheader("Gateway Test Console")
    st.caption(f"Target endpoint: `{GATEWAY_CHAT_URL}`")

    prompt = st.text_area(
        "Prompt",
        placeholder="Type a prompt to send through the Smart AI Middleman gateway...",
        height=120,
    )

    if st.button("Send", type="primary"):
        if not prompt.strip():
            st.warning("Please enter a prompt before sending.")
            return

        try:
            res = requests.post(
                GATEWAY_CHAT_URL,
                json={"prompt": prompt},
                timeout=15,
            )
            res.raise_for_status()
            payload = res.json()
        except requests.exceptions.ConnectionError:
            st.warning(
                "Could not connect to the gateway at http://localhost:8000. "
                "Make sure the FastAPI gateway service is running and try again."
            )
            return
        except requests.exceptions.Timeout:
            st.warning("The gateway request timed out after 15 seconds.")
            return
        except requests.exceptions.RequestException as exc:
            st.error(f"Gateway request failed: {exc}")
            return
        except ValueError:
            st.error("Gateway returned an invalid JSON response.")
            return

        # Display response text and contract telemetry fields.
        st.markdown("**Response**")
        st.write(payload.get("response", ""))

        m1, m2, m3 = st.columns(3)
        m1.metric("Cache Result", str(payload.get("cache_result", "unknown")))
        m2.metric("Model Used", str(payload.get("model_used", "unknown")))
        m3.metric("Latency", f"{payload.get('latency_ms', 0)} ms")

        t1, t2, t3 = st.columns(3)
        t1.metric("Input Tokens", f"{payload.get('input_tokens', 0):,}")
        t2.metric("Output Tokens", f"{payload.get('output_tokens', 0):,}")
        t3.metric("Tokens Saved", f"{payload.get('tokens_saved', 0):,}")


def main() -> None:
    """Configure page layout and render the 3-tab Streamlit dashboard."""
    st.set_page_config(page_title="Smart AI Middleman Dashboard", layout="wide")
    st.title("Smart AI Middleman — Analytics & Test Console")

    df = safe_load_data()

    tab_overview, tab_recommendations, tab_console = st.tabs(
        ["Overview", "Recommendations", "Test Console"]
    )

    with tab_overview:
        if df is None:
            st.warning(
                "Database not found or empty schema. Run `python dashboard/seed_data.py` "
                "or start the gateway first."
            )
        elif df.empty:
            st.info("No requests logged in `data/gateway.db` yet.")
        else:
            render_overview_tab(df)

    with tab_recommendations:
        if df is None:
            st.warning(
                "Database not found or empty schema. Run `python dashboard/seed_data.py` "
                "to populate sample metrics."
            )
        elif df.empty:
            st.info("Log some requests first to generate optimization recommendations.")
        else:
            render_recommendations_tab(df)

    with tab_console:
        render_test_console_tab()


if __name__ == "__main__":
    main()
