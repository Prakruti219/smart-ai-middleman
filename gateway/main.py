"""
FastAPI entrypoint for the Smart AI Middleman Gateway.
Implements the HTTP contract defined in CONTRACT.md:
  - GET  /health
  - POST /v1/chat
"""

import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway.llm import call_gemini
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
    Step 1 + Step 2:
      1. Keep the original prompt and sanitize it (remove fillers, collapse spaces).
      2. Forward the sanitized prompt to the Gemini LLM.
      3. Return the response formatted according to CONTRACT.md.
    """
    start_time = time.perf_counter()

    # Keep both original and sanitized prompts (both are logged to SQLite in Step 7)
    original_prompt = request.prompt
    cleaned_prompt = sanitize_prompt(original_prompt)

    # Estimate tokens saved by prompt sanitization (word-delta approximation)
    compression_saved = max(0, len(original_prompt.split()) - len(cleaned_prompt.split()))

    # Until Step 6 (complexity router), default to 'small' model tier
    model_tier = "small"

    try:
        response_text, input_tokens, output_tokens = call_gemini(
            prompt=cleaned_prompt,
            model_tier=model_tier,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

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
