import asyncio
import logging
import random
import re
import time
from collections.abc import Callable
from typing import Any

from google import genai
from google.genai import errors, types

from ragdoc.rag.store import LocalVectorStore

logger = logging.getLogger(__name__)

# HTTP codes worth retrying: rate limiting and transient server-side failures.
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

RAG_PROMPT_TEMPLATE = """You are a grounded assistant. Answer the user's question using ONLY the provided context snippets.
Answer directly and concisely. Do not open with phrases such as "Based on the provided context" or "According to the snippets", and do not mention snippet numbers.
If the context does not contain enough information to answer accurately, say "I don't know based on the provided context." Do not guess or use outside facts.

Context:
{context}

Question:
{question}
"""

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 2}


def lexical_blend_rerank(
    query: str,
    candidates: list[dict[str, Any]],
    vector_weight: float = 0.75,
    lexical_weight: float = 0.25,
) -> list[dict[str, Any]]:
    """Zero-quota reranker blending cosine similarity with query-term coverage."""
    query_tokens = _tokenize(query)
    reranked: list[dict[str, Any]] = []

    for item in candidates:
        vec_score = float(item.get("vector_score", item.get("score", 0.0)))
        if query_tokens:
            chunk_tokens = _tokenize(item.get("text", ""))
            overlap = len(query_tokens & chunk_tokens) / len(query_tokens)
        else:
            overlap = 0.0

        rerank_score = round(
            (vector_weight * vec_score) + (lexical_weight * overlap),
            4,
        )
        reranked.append(
            {
                **item,
                "lexical_overlap": round(overlap, 4),
                "rerank_score": rerank_score,
            }
        )

    reranked.sort(
        key=lambda item: (item["rerank_score"], item["vector_score"]),
        reverse=True,
    )
    for rank, item in enumerate(reranked, start=1):
        vec_rank = int(item.get("vector_rank", rank))
        item["rerank_rank"] = rank
        item["rank_delta"] = vec_rank - rank  # positive = moved up after rerank
        item["score"] = item["rerank_score"]
    return reranked


def _format_context(matches: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, match in enumerate(matches, start=1):
        blocks.append(
            f"[Snippet {idx} | source={match['source']} | "
            f"vec_rank={match.get('vector_rank', idx)} | "
            f"rerank_rank={match.get('rerank_rank', idx)} | "
            f"score={match['score']}]\n{match['text']}"
        )
    return "\n\n".join(blocks)


def _is_retryable(exc: errors.APIError) -> bool:
    return exc.code in RETRYABLE_STATUS_CODES


async def generate_with_retry(
    client: genai.Client,
    models: list[str],
    contents: str,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 8.0,
) -> types.GenerateContentResponse:
    """Call generate_content with async exponential backoff, falling back across models.

    Each model gets up to `max_attempts` tries on retryable errors (429/5xx).
    Non-retryable errors (e.g. 400 bad request, 403 auth) skip straight to the
    next model, since retrying the same request cannot succeed.
    """
    if not models:
        raise ValueError("At least one model is required")

    last_exc: Exception | None = None
    for model in models:
        for attempt in range(1, max_attempts + 1):
            try:
                return await client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                )
            except errors.APIError as exc:
                last_exc = exc
                if not _is_retryable(exc) or attempt == max_attempts:
                    logger.warning(
                        "Model %s failed (attempt %d/%d, code=%s); moving on",
                        model,
                        attempt,
                        max_attempts,
                        exc.code,
                    )
                    break
                # Full jitter keeps concurrent requests from retrying in lockstep.
                delay = random.uniform(
                    0, min(max_delay, base_delay * 2 ** (attempt - 1))
                )
                logger.info(
                    "Model %s returned %s; retrying in %.2fs (attempt %d/%d)",
                    model,
                    exc.code,
                    delay,
                    attempt,
                    max_attempts,
                )
                await asyncio.sleep(delay)

    assert last_exc is not None
    raise last_exc


async def answer_with_rag(
    client: genai.Client,
    store: LocalVectorStore,
    model: str,
    question: str,
    top_k: int = 3,
    candidate_k: int | None = None,
    rerank: bool = True,
    source_type: str | None = None,
    sources: list[str] | None = None,
    reranker: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    fallback_model: str | None = None,
) -> dict[str, Any]:
    """Retrieve candidates, optionally rerank, and generate a grounded answer."""
    effective_candidate_k = max(top_k, candidate_k or top_k * 2)

    t0 = time.perf_counter()
    query_vec = (
        (await store.embed_texts(client, [question]))[0] if store.records else []
    )
    t1 = time.perf_counter()

    candidates = store.search_by_vector(
        query_vec=query_vec,
        top_k=effective_candidate_k,
        source_type=source_type,
        sources=sources,
    )
    t2 = time.perf_counter()

    if not candidates:
        return {
            "answer": "No documents have been indexed yet. Ingest content first via POST /ingest.",
            "sources": [],
            "candidates": [],
            "rerank_enabled": rerank,
            "timings_ms": {
                "embed": round((t1 - t0) * 1000, 2),
                "retrieve": round((t2 - t1) * 1000, 2),
                "rerank": 0.0,
                "generate": 0.0,
            },
        }

    rerank_fn = reranker or lexical_blend_rerank
    if rerank:
        ranked = rerank_fn(question, candidates)[:top_k]
    else:
        ranked = [
            {
                **item,
                "rerank_rank": item["vector_rank"],
                "rerank_score": item["vector_score"],
                "rank_delta": 0,
            }
            for item in candidates[:top_k]
        ]
    t3 = time.perf_counter()

    prompt = RAG_PROMPT_TEMPLATE.format(
        context=_format_context(ranked),
        question=question,
    )

    models = [model]
    if fallback_model and fallback_model != model:
        models.append(fallback_model)

    response = await generate_with_retry(client, models, prompt)
    t4 = time.perf_counter()

    if not response.text:
        raise RuntimeError("Empty response received from model")

    return {
        "answer": response.text,
        "sources": ranked,
        "candidates": candidates,
        "rerank_enabled": rerank,
        "timings_ms": {
            "embed": round((t1 - t0) * 1000, 2),
            "retrieve": round((t2 - t1) * 1000, 2),
            "rerank": round((t3 - t2) * 1000, 2),
            "generate": round((t4 - t3) * 1000, 2),
        },
    }
