"""
FastAPI entrypoint for the Smart AI Middleman Gateway.
Implements the HTTP contract defined in CONTRACT.md:
  - GET  /health
  - POST /v1/chat
"""

from contextlib import asynccontextmanager
import logging
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway.config import SIMILARITY_THRESHOLD
from gateway.exact_cache import get_exact_cache, set_exact_cache
from gateway.llm import LLMUnavailableError, call_gemini, is_retryable_error
from gateway.request_logger import init_db, log_request
from gateway.router import classify_complexity
from gateway.safe_cache_guard import is_safe_to_reuse
from gateway.sanitizer import sanitize_prompt
from gateway.semantic_cache import (
    embed_prompt,
    search_semantic_cache,
    store_semantic_cache,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize the SQLite database folder and requests_log table on startup."""
    init_db()
    yield


app = FastAPI(
    title="Smart AI Middleman - Gateway",
    description="LLM proxy with verified semantic cache and Safe Cache Guard",
    version="0.1.0",
    lifespan=lifespan,
)


# --- Request & Response Schemas (strictly matching CONTRACT.md) ---

class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt to process")


class ChatResponse(BaseModel):
    response: str
    cache_result: str   # 'exact_hit' | 'semantic_hit' | 'rejected_hit' | 'miss'
    model_used: str     # 'small' | 'flagship' | 'none'
    latency_ms: int
    input_tokens: int
    output_tokens: int
    tokens_saved: int


# --- Endpoints ---

@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple health check required by CONTRACT.md."""
    return {"status": "ok"}


@app.post("/v1/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """
    Step 1 -> Step 2 -> Step 3 -> Step 4:
      1. Sanitize the incoming prompt (remove fillers, collapse whitespace).
      2. Check the in-memory exact-match cache (keyed by lowercased sanitized prompt).
         - On a hit: return immediately with cache_result='exact_hit', model_used='none'.
      3. On an exact miss: embed the sanitized prompt and search ChromaDB for the closest prompt.
         - If cosine similarity >= threshold from config (0.80): return stored response with
           cache_result='semantic_hit', model_used='none', and similarity score.
      4. On a semantic miss: call the Gemini LLM, store in both exact and semantic caches,
         and return with cache_result='miss' and similarity score.
    """
    start_time = time.perf_counter()

    # Step 2: Keep original prompt and produce sanitized prompt
    original_prompt = request.prompt
    cleaned_prompt = sanitize_prompt(original_prompt)

    # Step 3: Check exact-match cache first
    cached_entry = get_exact_cache(cleaned_prompt)
    if cached_entry is not None:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        try:
            log_request(
                prompt=original_prompt,
                prompt_compressed=cleaned_prompt,
                response=cached_entry["response"],
                cache_result="exact_hit",
                similarity=None,
                guard_reason=None,
                model_used="none",
                input_tokens=0,
                output_tokens=0,
                tokens_saved=cached_entry["tokens_used"],
                latency_ms=latency_ms,
            )
        except Exception:
            logger.exception("Unexpected error in log_request for exact_hit")
        return ChatResponse(
            response=cached_entry["response"],
            cache_result="exact_hit",
            model_used="none",
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            tokens_saved=cached_entry["tokens_used"],
        )

    # Step 4 & Step 5: On exact miss, embed prompt, search ChromaDB, and verify with Safe Cache Guard
    prompt_embedding = embed_prompt(cleaned_prompt)
    semantic_lookup = search_semantic_cache(
        sanitized_prompt=cleaned_prompt,
        threshold=SIMILARITY_THRESHOLD,
        embedding=prompt_embedding,
    )
    rejected_guard_reason: str | None = None
    if semantic_lookup["hit"] and semantic_lookup["response"] is not None:
        matched_prompt = semantic_lookup["matched_prompt"] or ""
        allowed, guard_reason = is_safe_to_reuse(cleaned_prompt, matched_prompt)
        if allowed:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            try:
                log_request(
                    prompt=original_prompt,
                    prompt_compressed=cleaned_prompt,
                    response=semantic_lookup["response"],
                    cache_result="semantic_hit",
                    similarity=semantic_lookup["similarity"],
                    guard_reason=None,
                    model_used="none",
                    input_tokens=0,
                    output_tokens=0,
                    tokens_saved=semantic_lookup["tokens_used"],
                    latency_ms=latency_ms,
                )
            except Exception:
                logger.exception("Unexpected error in log_request for semantic_hit")
            return ChatResponse(
                response=semantic_lookup["response"],
                cache_result="semantic_hit",
                model_used="none",
                latency_ms=latency_ms,
                input_tokens=0,
                output_tokens=0,
                tokens_saved=semantic_lookup["tokens_used"],
            )
        rejected_guard_reason = guard_reason
        logger.info(
            "Safe Cache Guard rejected semantic hit (similarity=%.4f): %s | new=%r | cached=%r",
            semantic_lookup["similarity"],
            guard_reason,
            cleaned_prompt,
            matched_prompt,
        )

    # Estimate tokens saved by prompt sanitization on a cache miss
    compression_saved = max(0, len(original_prompt.split()) - len(cleaned_prompt.split()))

    # Step 6: Classify prompt complexity to choose 'small' or 'flagship' model tier
    model_tier, routing_reason = classify_complexity(cleaned_prompt)
    logger.info(
        "Complexity router selected model_tier=%r: %s | prompt=%r",
        model_tier,
        routing_reason,
        cleaned_prompt,
    )

    try:
        response_text, input_tokens, output_tokens = call_gemini(
            prompt=cleaned_prompt,
            model_tier=model_tier,
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        if is_retryable_error(exc):
            raise HTTPException(
                status_code=503,
                detail="LLM service is temporarily unavailable due to high demand. Please try again shortly.",
            ) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Store result in exact-match cache and ChromaDB semantic cache
    set_exact_cache(
        sanitized_prompt=cleaned_prompt,
        response=response_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    store_semantic_cache(
        sanitized_prompt=cleaned_prompt,
        response=response_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        embedding=prompt_embedding,
    )

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    logged_cache_result = "rejected_hit" if rejected_guard_reason else "miss"

    try:
        log_request(
            prompt=original_prompt,
            prompt_compressed=cleaned_prompt,
            response=response_text,
            cache_result=logged_cache_result,
            similarity=semantic_lookup["similarity"],
            guard_reason=rejected_guard_reason,
            model_used=model_tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_saved=compression_saved,
            latency_ms=latency_ms,
        )
    except Exception:
        logger.exception("Unexpected error in log_request for %s", logged_cache_result)

    return ChatResponse(
        response=response_text,
        cache_result=logged_cache_result,
        model_used=model_tier,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tokens_saved=compression_saved,
    )
