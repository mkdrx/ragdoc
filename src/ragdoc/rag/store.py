import asyncio
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors

VALID_SOURCE_TYPES = {"local", "google_drive", "inline"}
_WHITESPACE_RE = re.compile(r"\s")
_RETRY_IN_RE = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)

# Free-tier embedding quota is per minute, so one wait of up to a minute is
# usually enough for the next batch to go through.
EMBED_QUOTA_RETRIES = 3
MAX_QUOTA_WAIT_SECONDS = 65.0


def retry_after_seconds(exc: Exception, default: float = 30.0) -> float:
    """Seconds to wait after a quota error, from Gemini's "retry in Xs" hint."""
    match = _RETRY_IN_RE.search(str(exc))
    return float(match.group(1)) if match else default


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for normalized text content."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def chunk_text(
    text: str,
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks.

    Chunks end at the best available boundary (paragraph, then line, then
    word) and the next chunk starts `chunk_overlap` characters before that end,
    snapped forward to a word start, so no chunk begins or ends mid-word.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    step = chunk_size - chunk_overlap

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            # Never cut in the first half-step, so chunks stay reasonably long.
            floor = start + step // 2
            for sep in ("\n\n", "\n", " "):
                split_pos = cleaned.rfind(sep, floor, end)
                if split_pos > start:
                    end = split_pos
                    break

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        # Overlap with the chunk's actual end, not start + step: when the chunk
        # was cut early at a paragraph break, a fixed step would skip the text
        # between the cut and start + step, and it would never be indexed.
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        # Snap forward to the start of the next word (never past `end`).
        if next_start > 0 and not cleaned[next_start - 1].isspace():
            space = _WHITESPACE_RE.search(cleaned, next_start, end)
            next_start = space.end() if space else end
        start = next_start

    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _infer_source_type(record: dict[str, Any]) -> str:
    existing = record.get("source_type")
    if isinstance(existing, str) and existing in VALID_SOURCE_TYPES:
        return existing
    source = str(record.get("source", ""))
    if source == "inline":
        return "inline"
    if source.startswith("gdrive:"):
        return "google_drive"
    return "local"


class LocalVectorStore:
    """Lightweight JSON-backed vector store for RAGDoc experimentation."""

    def __init__(
        self,
        index_path: Path,
        embedding_model: str = "gemini-embedding-001",
    ) -> None:
        self.index_path = index_path
        self.embedding_model = embedding_model
        self.records: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self.records = []
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    source = str(item.get("source", "unknown"))
                    source_type = _infer_source_type(item)
                    self.records.append(
                        {
                            **item,
                            "source": source,
                            "source_type": source_type,
                            "source_id": str(item.get("source_id", source)),
                        }
                    )

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self.records, ensure_ascii=False),
            encoding="utf-8",
        )

    def has_content_hash(self, content_hash: str, source: str | None = None) -> bool:
        """Return True if a record with `content_hash` is already indexed."""
        for record in self.records:
            if record.get("content_hash") == content_hash and (
                source is None or record.get("source") == source
            ):
                return True
        return False

    def list_sources(
        self,
        source_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return each unique source, its type, and its indexed chunk count."""
        grouped: dict[str, dict[str, Any]] = {}
        for record in self.records:
            rec_type = _infer_source_type(record)
            if source_type is not None and rec_type != source_type:
                continue
            source = str(record.get("source", "unknown"))
            if source not in grouped:
                grouped[source] = {
                    "source": source,
                    "source_type": rec_type,
                    "source_id": str(record.get("source_id", source)),
                    "chunks": 0,
                }
            grouped[source]["chunks"] += 1

        return list(grouped.values())

    def delete_by_source(self, source: str) -> int:
        """Remove all chunks matching `source` and persist the updated index."""
        before = len(self.records)
        self.records = [
            record for record in self.records if record.get("source") != source
        ]
        removed = before - len(self.records)
        if removed > 0:
            self._save()
        return removed

    async def embed_texts(
        self,
        client: genai.Client,
        texts: list[str],
        batch_size: int = 64,
    ) -> list[list[float]]:
        """Embed strings in batches to stay under Gemini's 100-item batch limit.

        On a quota error (429) it waits as long as Gemini asks and retries the
        batch, so documents larger than the per-minute quota still ingest.
        """
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = await self._embed_batch(client, batch)
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings, received {len(embeddings)}"
                )
            for emb in embeddings:
                values = getattr(emb, "values", None)
                if not values:
                    raise RuntimeError("Embedding response missing vector values")
                vectors.append(list(values))

        return vectors

    async def _embed_batch(self, client: genai.Client, batch: list[str]) -> Any:
        for attempt in range(EMBED_QUOTA_RETRIES + 1):
            try:
                return await client.aio.models.embed_content(
                    model=self.embedding_model,
                    contents=batch,
                )
            except errors.APIError as exc:
                if exc.code != 429 or attempt == EMBED_QUOTA_RETRIES:
                    raise
                wait = min(retry_after_seconds(exc), MAX_QUOTA_WAIT_SECONDS)
                await asyncio.sleep(wait + 1)
        raise AssertionError("unreachable")

    async def add_text(
        self,
        client: genai.Client,
        text: str,
        source: str = "inline",
        source_type: str | None = None,
        source_id: str | None = None,
        chunk_size: int = 600,
        chunk_overlap: int = 120,
    ) -> int:
        """Chunk, embed, and persist text. Returns 0 if already indexed with same hash."""
        cleaned = text.strip()
        if not cleaned:
            return 0

        content_hash = compute_content_hash(cleaned)
        if self.has_content_hash(content_hash, source=source):
            return 0

        chunks = chunk_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            return 0

        resolved_type = (
            source_type
            if source_type in VALID_SOURCE_TYPES
            else ("inline" if source == "inline" else "local")
        )
        resolved_id = source_id or source

        vectors = await self.embed_texts(client, chunks)
        start_idx = len(self.records)

        for offset, (chunk, vector) in enumerate(zip(chunks, vectors)):
            chunk_id = f"{source}:{start_idx + offset}"
            self.records.append(
                {
                    "id": chunk_id,
                    "chunk_id": chunk_id,
                    "source": source,
                    "source_type": resolved_type,
                    "source_id": resolved_id,
                    "content_hash": content_hash,
                    "text": chunk,
                    "embedding": vector,
                }
            )

        self._save()
        return len(chunks)

    def search_by_vector(
        self,
        query_vec: list[float],
        top_k: int = 3,
        source_type: str | None = None,
        sources: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Score stored chunks against a precomputed query vector."""
        if not self.records:
            return []

        allowed_sources = set(sources) if sources else None
        scored: list[dict[str, Any]] = []

        for record in self.records:
            rec_type = _infer_source_type(record)
            if source_type is not None and rec_type != source_type:
                continue
            source = str(record.get("source", "unknown"))
            if allowed_sources is not None and source not in allowed_sources:
                continue

            score = cosine_similarity(query_vec, record["embedding"])
            chunk_id = str(record.get("chunk_id") or record["id"])
            scored.append(
                {
                    "id": record["id"],
                    "chunk_id": chunk_id,
                    "source": source,
                    "source_type": rec_type,
                    "source_id": str(record.get("source_id", source)),
                    "text": record["text"],
                    "vector_score": round(score, 4),
                    "score": round(score, 4),
                }
            )

        scored.sort(key=lambda item: item["vector_score"], reverse=True)
        for rank, item in enumerate(scored[:top_k], start=1):
            item["vector_rank"] = rank
        return scored[:top_k]

    async def search(
        self,
        client: genai.Client,
        query: str,
        top_k: int = 3,
        source_type: str | None = None,
        sources: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Embed the query with the same model and return top_k closest chunks."""
        if not self.records:
            return []

        query_vec = (await self.embed_texts(client, [query]))[0]
        return self.search_by_vector(
            query_vec=query_vec,
            top_k=top_k,
            source_type=source_type,
            sources=sources,
        )
