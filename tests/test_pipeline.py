"""Tests for the hybrid reranker, retry logic, and the end-to-end RAG pipeline."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from ragdoc.rag import pipeline
from ragdoc.rag.pipeline import (
    answer_with_rag,
    generate_with_retry,
    lexical_blend_rerank,
)


def _candidate(chunk_id: str, text: str, score: float, rank: int) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "chunk_id": chunk_id,
        "source": "doc.md",
        "text": text,
        "vector_score": score,
        "score": score,
        "vector_rank": rank,
    }


# ----------------------------------------------------------------- reranker


def test_rerank_promotes_chunk_with_exact_query_terms() -> None:
    candidates = [
        _candidate("a", "A general overview of European travel.", 0.80, 1),
        _candidate("b", "The Venice access fee started in 2024.", 0.78, 2),
    ]

    ranked = lexical_blend_rerank("When did the Venice access fee start?", candidates)

    assert [c["id"] for c in ranked] == ["b", "a"]
    assert ranked[0]["rank_delta"] == 1  # moved up one place
    assert ranked[1]["rank_delta"] == -1
    assert ranked[0]["lexical_overlap"] > ranked[1]["lexical_overlap"]


def test_rerank_blends_scores_with_weights() -> None:
    [item] = lexical_blend_rerank("venice fee", [_candidate("a", "venice fee", 0.6, 1)])
    # 0.75 * 0.6 + 0.25 * 1.0 (full term coverage)
    assert item["rerank_score"] == pytest.approx(0.7)
    assert item["score"] == item["rerank_score"]


def test_rerank_without_query_terms_keeps_vector_order() -> None:
    candidates = [
        _candidate("a", "alpha", 0.9, 1),
        _candidate("b", "beta", 0.5, 2),
    ]
    # Every token is 2 chars or shorter, so it is ignored.
    ranked = lexical_blend_rerank("is it", candidates)

    assert [c["id"] for c in ranked] == ["a", "b"]
    assert all(c["lexical_overlap"] == 0.0 for c in ranked)


# ------------------------------------------------------------------ retries


def _api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": "boom", "status": "ERR"}})


class FlakyModels:
    """generate_content that fails with the given codes, then succeeds."""

    def __init__(self, failures: dict[str, list[int]]) -> None:
        self.failures = failures
        self.calls: list[str] = []

    async def generate_content(self, model: str, contents: str) -> Any:
        self.calls.append(model)
        queue = self.failures.get(model, [])
        if queue:
            raise _api_error(queue.pop(0))
        return SimpleNamespace(text=f"answer from {model}")


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def instant(_seconds: float) -> None:
        return None

    monkeypatch.setattr(pipeline.asyncio, "sleep", instant)


def _client(models: FlakyModels) -> Any:
    return SimpleNamespace(aio=SimpleNamespace(models=models))


def test_retries_transient_errors_then_succeeds(no_sleep) -> None:
    models = FlakyModels({"main": [429, 503]})

    response = asyncio.run(generate_with_retry(_client(models), ["main"], "prompt"))

    assert response.text == "answer from main"
    assert models.calls == ["main", "main", "main"]


def test_non_retryable_error_falls_back_to_next_model(no_sleep) -> None:
    models = FlakyModels({"main": [400]})

    response = asyncio.run(
        generate_with_retry(_client(models), ["main", "backup"], "prompt")
    )

    assert response.text == "answer from backup"
    assert models.calls == ["main", "backup"]


def test_raises_last_error_when_all_models_fail(no_sleep) -> None:
    models = FlakyModels({"main": [500, 500, 500]})

    with pytest.raises(errors.APIError):
        asyncio.run(generate_with_retry(_client(models), ["main"], "prompt"))
    assert len(models.calls) == 3


# ----------------------------------------------------------------- pipeline


def _seed(store, client) -> None:
    for source, text in [
        ("paris.md", "Paris France tower museum."),
        ("rome.md", "Rome Italy colosseum history."),
        ("berlin.md", "Berlin Germany wall history."),
    ]:
        asyncio.run(store.add_text(client=client, text=text, source=source))


def _ask(store, client, **kwargs: Any) -> dict[str, Any]:
    return asyncio.run(
        answer_with_rag(
            client=client,
            store=store,
            model="test-model",
            question="Rome Italy?",
            **kwargs,
        )
    )


def test_answer_with_empty_store_asks_for_ingest(store, fake_client) -> None:
    result = _ask(store, fake_client)

    assert "No documents have been indexed" in result["answer"]
    assert result["sources"] == []
    assert fake_client.models.generate_calls == []


def test_answer_returns_ranked_sources_and_timings(store, fake_client) -> None:
    _seed(store, fake_client)

    result = _ask(store, fake_client, top_k=2, candidate_k=3)

    assert result["answer"] == "Fake answer."
    assert result["sources"][0]["source"] == "rome.md"
    assert len(result["sources"]) == 2
    assert len(result["candidates"]) == 3
    assert set(result["timings_ms"]) == {"embed", "retrieve", "rerank", "generate"}
    # The retrieved snippets are what the model is grounded on.
    prompt = fake_client.models.generate_calls[0]["contents"]
    assert "Rome Italy colosseum history." in prompt


def test_vector_only_mode_keeps_vector_order(store, fake_client) -> None:
    _seed(store, fake_client)

    result = _ask(store, fake_client, top_k=3, rerank=False)

    assert result["rerank_enabled"] is False
    assert [s["rerank_rank"] for s in result["sources"]] == [
        s["vector_rank"] for s in result["sources"]
    ]
    assert all(s["rank_delta"] == 0 for s in result["sources"])


def test_custom_reranker_is_used(store, fake_client) -> None:
    _seed(store, fake_client)

    def reverse(_question: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = list(reversed(items))
        for rank, item in enumerate(out, start=1):
            item.update(rerank_rank=rank, rerank_score=item["vector_score"])
        return out

    result = _ask(store, fake_client, top_k=1, candidate_k=3, reranker=reverse)

    assert result["sources"][0]["vector_rank"] == 3
