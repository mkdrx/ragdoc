"""API tests: the FastAPI app with a fake Gemini client and a temp index."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from ragdoc import main
from ragdoc.config import get_settings
from ragdoc.rag import pipeline
from ragdoc.rag.store import LocalVectorStore


@pytest.fixture
def api(
    monkeypatch: pytest.MonkeyPatch, fake_client, index_path
) -> Iterator[TestClient]:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    get_settings.cache_clear()
    main._rate_hits.clear()

    # No `with` block: the lifespan (which builds a real Gemini client) is
    # skipped, and the fakes are installed on app.state instead.
    main.app.state.genai_client = fake_client
    main.app.state.vector_store = LocalVectorStore(index_path)
    yield TestClient(main.app)

    get_settings.cache_clear()
    main._rate_hits.clear()


def _ingest(api: TestClient, text: str, source: str):
    return api.post("/ingest", json={"text": text, "source": source})


def test_health(api: TestClient) -> None:
    assert api.get("/health").json() == {"status": "ok"}


def test_ingest_list_and_delete_flow(api: TestClient) -> None:
    first = _ingest(api, "Paris France tower.", "paris.md")
    assert first.status_code == 200
    assert first.json() == {"source": "paris.md", "chunks_added": 1, "total_chunks": 1}

    # Re-ingesting the same text is deduplicated.
    assert _ingest(api, "Paris France tower.", "paris.md").json()["chunks_added"] == 0

    docs = api.get("/documents").json()
    assert docs["total_chunks"] == 1
    assert docs["documents"][0]["source"] == "paris.md"

    deleted = api.delete("/documents/paris.md")
    assert deleted.json() == {"source": "paris.md", "deleted_chunks": 1}
    assert api.get("/documents").json()["documents"] == []


def test_delete_unknown_source_is_404(api: TestClient) -> None:
    assert api.delete("/documents/missing.md").status_code == 404


def test_ingest_rejects_empty_text(api: TestClient) -> None:
    assert _ingest(api, "   ", "empty.md").status_code == 400


def test_ingest_rejects_oversized_document(api: TestClient) -> None:
    response = _ingest(api, "x" * (main.MAX_INGEST_CHARS + 1), "big.md")
    assert response.status_code == 413


def test_rag_returns_answer_with_sources(api: TestClient) -> None:
    _ingest(api, "Rome Italy colosseum.", "rome.md")
    _ingest(api, "Berlin Germany wall.", "berlin.md")

    response = api.post("/rag", json={"question": "Rome Italy?", "top_k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Fake answer."
    assert body["sources"][0]["source"] == "rome.md"
    assert body["rerank_enabled"] is True


def test_rag_validates_top_k(api: TestClient) -> None:
    response = api.post("/rag", json={"question": "Rome?", "top_k": 50})
    assert response.status_code == 422


def test_ingest_is_rate_limited(api: TestClient) -> None:
    limit, _window = main.RATE_LIMITS["/ingest"]
    for i in range(limit):
        assert _ingest(api, f"Paris {i}", f"doc{i}.md").status_code == 200

    blocked = _ingest(api, "one too many", "extra.md")

    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


def test_gemini_quota_error_maps_to_429(
    api: TestClient, fake_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_sleep(_seconds: float) -> None:
        return None

    # Skip the real backoff between generation retries.
    monkeypatch.setattr(pipeline.asyncio, "sleep", no_sleep)
    _ingest(api, "Rome Italy colosseum.", "rome.md")

    async def quota_exceeded(model: str, contents: str):
        raise errors.APIError(
            429,
            {
                "error": {
                    "message": "Quota exceeded. Please retry in 23.4s.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    fake_client.models.generate_content = quota_exceeded

    response = api.post("/rag", json={"question": "Rome?"})

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "24"


def test_other_gemini_errors_map_to_502(api: TestClient, fake_client) -> None:
    async def broken(model: str, contents: list[str]):
        raise errors.APIError(403, {"error": {"message": "bad key", "status": "X"}})

    fake_client.models.embed_content = broken

    assert _ingest(api, "Rome Italy.", "rome.md").status_code == 502
