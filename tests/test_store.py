"""Unit tests for chunking, similarity, and the JSON-backed vector store."""

from __future__ import annotations

import asyncio
import json

import pytest
from google.genai import errors

from ragdoc.rag import store as store_module
from ragdoc.rag.store import (
    LocalVectorStore,
    chunk_text,
    compute_content_hash,
    cosine_similarity,
    retry_after_seconds,
)

# ------------------------------------------------------------------ hashing


def test_content_hash_ignores_surrounding_whitespace() -> None:
    assert compute_content_hash("  hello\n") == compute_content_hash("hello")


def test_content_hash_differs_for_different_text() -> None:
    assert compute_content_hash("hello") != compute_content_hash("hello!")


# ----------------------------------------------------------------- chunking


def test_chunk_text_empty_returns_no_chunks() -> None:
    assert chunk_text("   \n  ") == []


def test_chunk_text_short_text_is_one_chunk() -> None:
    assert chunk_text("A short paragraph.") == ["A short paragraph."]


def test_chunk_text_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, chunk_overlap=100)


def test_chunks_respect_size_and_cover_all_words() -> None:
    paragraphs = [f"Paragraph {i} " + "word " * 40 for i in range(20)]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, chunk_size=300, chunk_overlap=60)

    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    joined = " ".join(chunks)
    for i in range(20):
        assert f"Paragraph {i} " in joined


@pytest.mark.parametrize(("size", "overlap"), [(600, 120), (300, 60), (200, 0)])
def test_chunks_never_drop_text(size: int, overlap: int) -> None:
    """Regression: cutting at a paragraph break used to skip the text after it."""
    # Unique words, so each chunk can only be located at one place in the text.
    paragraphs = [
        " ".join(f"w{i}x{j}" for j in range(5 + (i * 7) % 40)) for i in range(40)
    ]
    text = "\n\n".join(paragraphs).strip()

    chunks = chunk_text(text, chunk_size=size, chunk_overlap=overlap)

    covered = [False] * len(text)
    pos = 0
    for chunk in chunks:
        start = text.index(chunk, pos)
        covered[start : start + len(chunk)] = [True] * len(chunk)
        pos = start + 1
    uncovered = {ch for ch, ok in zip(text, covered, strict=True) if not ok}
    assert uncovered <= {" ", "\n"}


def test_chunks_start_and_end_on_word_boundaries() -> None:
    words = [f"word{i}" for i in range(400)]
    text = " ".join(words)  # no line breaks: forces word-level cuts

    chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)

    vocabulary = set(words)
    for chunk in chunks:
        tokens = chunk.split()
        assert tokens[0] in vocabulary
        assert tokens[-1] in vocabulary


def test_chunk_text_prefers_paragraph_boundaries() -> None:
    first = "First paragraph. " * 10  # ~170 chars
    second = "Second paragraph. " * 10
    chunks = chunk_text(f"{first}\n\n{second}", chunk_size=250, chunk_overlap=50)

    assert chunks[0] == first.strip()


# --------------------------------------------------------------- similarity


def test_cosine_identical_vectors_is_one() -> None:
    assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors_is_zero() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("a", "b"),
    [([], [1.0]), ([1.0, 2.0], [1.0]), ([0.0, 0.0], [1.0, 1.0])],
)
def test_cosine_degenerate_inputs_return_zero(a: list[float], b: list[float]) -> None:
    assert cosine_similarity(a, b) == 0.0


# ------------------------------------------------------------- vector store


def _ingest(store: LocalVectorStore, client, text: str, source: str) -> int:
    return asyncio.run(store.add_text(client=client, text=text, source=source))


def test_add_text_persists_chunks_to_disk(store, fake_client, index_path) -> None:
    added = _ingest(store, fake_client, "Paris is in France.", "paris.md")

    assert added == 1
    saved = json.loads(index_path.read_text(encoding="utf-8"))
    assert saved[0]["source"] == "paris.md"
    assert saved[0]["text"] == "Paris is in France."
    assert saved[0]["embedding"]


def test_add_text_deduplicates_same_content(store, fake_client) -> None:
    assert _ingest(store, fake_client, "Paris is in France.", "paris.md") == 1
    assert _ingest(store, fake_client, "  Paris is in France.  ", "paris.md") == 0
    assert len(store.records) == 1
    # The duplicate must not cost another embedding call.
    assert len(fake_client.models.embed_calls) == 1


def test_same_content_under_a_new_source_is_indexed(store, fake_client) -> None:
    _ingest(store, fake_client, "Paris is in France.", "a.md")
    assert _ingest(store, fake_client, "Paris is in France.", "b.md") == 1


def test_embed_texts_batches_requests(store, fake_client) -> None:
    vectors = asyncio.run(
        store.embed_texts(fake_client, [f"text {i}" for i in range(5)], batch_size=2)
    )
    assert len(vectors) == 5
    assert [len(batch) for batch in fake_client.models.embed_calls] == [2, 2, 1]


def test_search_ranks_by_similarity(store, fake_client) -> None:
    _ingest(store, fake_client, "Paris France tower museum.", "paris.md")
    _ingest(store, fake_client, "Rome Italy colosseum.", "rome.md")
    _ingest(store, fake_client, "Berlin Germany wall.", "berlin.md")

    results = asyncio.run(store.search(fake_client, "Rome Italy", top_k=2))

    assert results[0]["source"] == "rome.md"
    assert [r["vector_rank"] for r in results] == [1, 2]
    assert results[0]["vector_score"] >= results[1]["vector_score"]


def test_search_filters_by_source(store, fake_client) -> None:
    _ingest(store, fake_client, "Paris France.", "paris.md")
    _ingest(store, fake_client, "Rome Italy.", "rome.md")

    results = asyncio.run(
        store.search(fake_client, "Rome Italy", top_k=5, sources=["paris.md"])
    )

    assert {r["source"] for r in results} == {"paris.md"}


def test_list_and_delete_sources(store, fake_client, index_path) -> None:
    _ingest(store, fake_client, "Paris France.", "paris.md")
    _ingest(store, fake_client, "Rome Italy.", "rome.md")

    assert {d["source"]: d["chunks"] for d in store.list_sources()} == {
        "paris.md": 1,
        "rome.md": 1,
    }

    assert store.delete_by_source("paris.md") == 1
    assert store.delete_by_source("missing.md") == 0

    reloaded = LocalVectorStore(index_path)
    assert [d["source"] for d in reloaded.list_sources()] == ["rome.md"]


def test_load_infers_missing_source_metadata(index_path) -> None:
    index_path.write_text(
        json.dumps(
            [
                {"id": "a", "source": "gdrive:123", "text": "x", "embedding": [1.0]},
                {"id": "b", "source": "guide.md", "text": "y", "embedding": [1.0]},
            ]
        ),
        encoding="utf-8",
    )

    store = LocalVectorStore(index_path)

    assert [r["source_type"] for r in store.records] == ["google_drive", "local"]
    assert store.records[1]["source_id"] == "guide.md"


# ------------------------------------------------------------ quota retries


def _quota_error(message: str = "Quota exceeded. Please retry in 12.5s.") -> Exception:
    return errors.APIError(429, {"error": {"message": message, "status": "X"}})


def test_retry_after_parses_gemini_hint() -> None:
    assert retry_after_seconds(_quota_error()) == 12.5
    assert retry_after_seconds(_quota_error("no hint"), default=7) == 7


def test_embedding_waits_out_quota_errors(
    store, fake_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []

    async def record_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(store_module.asyncio, "sleep", record_sleep)
    real_embed = fake_client.models.embed_content
    failures = [_quota_error()]

    async def flaky_embed(model: str, contents: list[str]):
        if failures:
            raise failures.pop()
        return await real_embed(model=model, contents=contents)

    fake_client.models.embed_content = flaky_embed

    vectors = asyncio.run(store.embed_texts(fake_client, ["paris", "rome"]))

    assert len(vectors) == 2
    assert waits == [13.5]  # Gemini's hint plus a one-second margin


def test_embedding_gives_up_after_repeated_quota_errors(
    store, fake_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_sleep(_seconds: float) -> None:
        return None

    async def always_quota(model: str, contents: list[str]):
        raise _quota_error()

    monkeypatch.setattr(store_module.asyncio, "sleep", no_sleep)
    fake_client.models.embed_content = always_quota

    with pytest.raises(errors.APIError):
        asyncio.run(store.embed_texts(fake_client, ["paris"]))
