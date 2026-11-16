"""
FastAPI entrypoint for the Smart AI Middleman Gateway.
Implements the HTTP contract defined in CONTRACT.md:
  - GET  /health
  - POST /v1/chat
"""

import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway.exact_cache import get_exact_cache, set_exact_cache
from gateway.llm import LLMUnavailableError, call_gemini, is_retryable_error
from gateway.sanitizer import sanitize_prompt

app = FastAPI(
    title="Smart AI Middleman - Gateway",
    description="LLM proxy with verified semantic cache and Safe Cache Guard",
    version="0.1.0",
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
    Step 1 -> Step 2 -> Step 3:
      1. Sanitize the incoming prompt (remove fillers, collapse whitespace).
      2. Check the in-memory exact-match cache (keyed by lowercased sanitized prompt).
         - On a hit: return immediately with cache_result='exact_hit', model_used='none',
           output_tokens=0, and tokens_saved equal to the original call's tokens.
      3. On a miss: call the Gemini LLM, store the result in the exact cache, and return.
    """
    start_time = time.perf_counter()

    # Step 2: Keep original prompt and produce sanitized prompt
    original_prompt = request.prompt
    cleaned_prompt = sanitize_prompt(original_prompt)

    # Step 3: Check exact-match cache first
    cached_entry = get_exact_cache(cleaned_prompt)
    if cached_entry is not None:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return ChatResponse(
            response=cached_entry["response"],
            cache_result="exact_hit",
            model_used="none",
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            tokens_saved=cached_entry["tokens_used"],
        )

    # Estimate tokens saved by prompt sanitization on a cache miss
    compression_saved = max(0, len(original_prompt.split()) - len(cleaned_prompt.split()))

    # Until Step 6 (complexity router), default to 'small' model tier
    model_tier = "small"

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

    # Store result in exact-match cache for future identical/sanitized requests
    set_exact_cache(
        sanitized_prompt=cleaned_prompt,
        response=response_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    latency_ms = int((time.perf_counter() - start_time) * 1000)

    return ChatResponse(
        response=response_text,
        cache_result="miss",
        model_used=model_tier,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tokens_saved=compression_saved,
    )
