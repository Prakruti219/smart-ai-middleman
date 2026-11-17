"""
Step 4: Semantic Cache using sentence-transformers (all-MiniLM-L6-v2) and ChromaDB.

Embeds sanitized prompts into a persistent ChromaDB collection stored at `data/chroma`
using cosine distance (`hnsw:space = cosine`).
"""

import hashlib
from typing import TypedDict

import chromadb
from sentence_transformers import SentenceTransformer

from gateway.config import (
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
    SIMILARITY_THRESHOLD,
)

COLLECTION_NAME = "semantic_cache"


class SemanticCacheResult(TypedDict):
    hit: bool
    similarity: float
    response: str | None
    matched_prompt: str | None
    input_tokens: int
    output_tokens: int
    tokens_used: int


_embedder: SentenceTransformer | None = None
_chroma_client: chromadb.ClientAPI | None = None


def get_embedder() -> SentenceTransformer:
    """Lazily initialize and return the SentenceTransformer embedding model."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


def embed_prompt(sanitized_prompt: str) -> list[float]:
    """Compute a normalized embedding vector for the sanitized prompt."""
    model = get_embedder()
    vector = model.encode(sanitized_prompt, normalize_embeddings=True)
    if hasattr(vector, "tolist"):
        return vector.tolist()
    return list(vector)


def get_chroma_collection():
    """Return the persistent ChromaDB collection configured with cosine similarity."""
    global _chroma_client
    if _chroma_client is None:
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
    return _chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def search_semantic_cache(
    sanitized_prompt: str,
    threshold: float = SIMILARITY_THRESHOLD,
    embedding: list[float] | None = None,
) -> SemanticCacheResult:
    """
    Search ChromaDB for the closest stored prompt by cosine similarity.

    Args:
        sanitized_prompt: Cleaned prompt string.
        threshold: Minimum cosine similarity required for a semantic hit (defaults to config).
        embedding: Optional precomputed embedding vector for the prompt.

    Returns:
        SemanticCacheResult containing `hit`, `similarity`, stored `response`, and token counts.
    """
    collection = get_chroma_collection()
    if collection.count() == 0:
        return {
            "hit": False,
            "similarity": 0.0,
            "response": None,
            "matched_prompt": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "tokens_used": 0,
        }

    query_embedding = embedding if embedding is not None else embed_prompt(sanitized_prompt)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1,
        include=["documents", "metadatas", "distances"],
    )

    distances = results.get("distances") or [[]]
    if not distances or not distances[0]:
        return {
            "hit": False,
            "similarity": 0.0,
            "response": None,
            "matched_prompt": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "tokens_used": 0,
        }

    # Chroma cosine distance = 1 - cosine_similarity
    distance = float(distances[0][0])
    similarity = round(max(0.0, min(1.0, 1.0 - distance)), 4)

    metadatas = results.get("metadatas") or [[{}]]
    documents = results.get("documents") or [[""]]
    metadata = (metadatas[0][0] if metadatas and metadatas[0] else None) or {}
    matched_doc = documents[0][0] if documents and documents[0] else ""
    matched_prompt = str(metadata.get("prompt", matched_doc or ""))

    if similarity >= threshold:
        return {
            "hit": True,
            "similarity": similarity,
            "response": str(metadata.get("response", "")),
            "matched_prompt": matched_prompt,
            "input_tokens": int(metadata.get("input_tokens", 0)),
            "output_tokens": int(metadata.get("output_tokens", 0)),
            "tokens_used": int(metadata.get("tokens_used", 0)),
        }

    return {
        "hit": False,
        "similarity": similarity,
        "response": None,
        "matched_prompt": matched_prompt,
        "input_tokens": 0,
        "output_tokens": 0,
        "tokens_used": 0,
    }


def store_semantic_cache(
    sanitized_prompt: str,
    response: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    embedding: list[float] | None = None,
) -> None:
    """Store a sanitized prompt, its response, and its embedding vector in ChromaDB."""
    collection = get_chroma_collection()
    vec = embedding if embedding is not None else embed_prompt(sanitized_prompt)
    doc_id = hashlib.sha256(sanitized_prompt.strip().lower().encode("utf-8")).hexdigest()

    collection.upsert(
        ids=[doc_id],
        embeddings=[vec],
        documents=[sanitized_prompt],
        metadatas=[
            {
                "prompt": sanitized_prompt,
                "response": response,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "tokens_used": int(input_tokens + output_tokens),
            }
        ],
    )


def clear_semantic_cache() -> None:
    """Clear all entries from the ChromaDB semantic cache collection (used in unit tests)."""
    collection = get_chroma_collection()
    existing = collection.get()
    ids = existing.get("ids") if existing else None
    if ids:
        collection.delete(ids=ids)
