import math
import time
from collections import defaultdict, deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import errors
from pydantic import BaseModel, Field

from ragdoc.config import get_settings
from ragdoc.rag.pipeline import answer_with_rag
from ragdoc.rag.store import LocalVectorStore, retry_after_seconds

SourceType = Literal["local", "google_drive", "inline"]

MAX_INGEST_CHARS = 200_000
MAX_CHUNKS_PER_INGEST = 120
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

RATE_LIMITS: dict[str, tuple[int, float]] = {
    "/ingest": (6, 60.0),
    "/rag": (20, 60.0),
}
_rate_hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, endpoint: str) -> None:
    limit, window_seconds = RATE_LIMITS[endpoint]
    now = time.monotonic()
    bucket = _rate_hits[(_client_ip(request), endpoint)]

    while bucket and now - bucket[0] >= window_seconds:
        bucket.popleft()

    if len(bucket) >= limit:
        retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded for {endpoint}. Retry in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )

    bucket.append(now)


def _upstream_error(exc: Exception, action: str) -> HTTPException:
    """Map a failed Gemini call to an HTTP error.

    Quota errors become 429 with Retry-After, so clients can wait and retry;
    anything else is a 502 (the upstream service failed).
    """
    if isinstance(exc, errors.APIError) and exc.code == 429:
        retry_after = math.ceil(retry_after_seconds(exc))
        return HTTPException(
            status_code=429,
            detail=f"Gemini API quota exceeded. Retry in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )
    return HTTPException(status_code=502, detail=f"{action} failed: {exc}")


def _validate_ingest_size(content: str, chunk_size: int, chunk_overlap: int) -> None:
    if len(content) > MAX_INGEST_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Document exceeds maximum size of {MAX_INGEST_CHARS} characters.",
        )

    step = max(1, chunk_size - chunk_overlap)
    estimated_chunks = max(1, math.ceil(len(content) / step))
    if estimated_chunks > MAX_CHUNKS_PER_INGEST:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Estimated chunk count ({estimated_chunks}) exceeds limit "
                f"({MAX_CHUNKS_PER_INGEST}). Increase chunk_size or trim the document."
            ),
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    settings = get_settings()
    client = genai.Client(api_key=settings.gemini_api_key)
    app.state.genai_client = client
    app.state.vector_store = LocalVectorStore(settings.vector_index_path)
    yield
    await client.aio.aclose()


app = FastAPI(title="RAGDoc API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"https://.*\.vercel\.app$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


# SCHEMAS
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User prompt or query")
    session_id: str | None = Field(default=None, description="Optional chat session ID")


class ChatResponse(BaseModel):
    reply: str
    session_id: str | None = None


# RAG schemas
class IngestRequest(BaseModel):
    text: str | None = Field(default=None, description="Raw text to chunk and index")
    file_path: str | None = Field(
        default=None,
        description="Optional path to a .md or .txt file to ingest",
    )
    source: str = Field(default="inline", description="Label for the source")
    source_type: SourceType | None = Field(
        default=None,
        description="Optional source category (local, google_drive, inline)",
    )
    source_id: str | None = Field(
        default=None,
        description="Optional stable external/source identifier",
    )
    chunk_size: int = Field(default=600, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)


class IngestResponse(BaseModel):
    source: str
    chunks_added: int
    total_chunks: int


class RagRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)
    candidate_k: int | None = Field(
        default=None,
        ge=1,
        le=30,
        description="Number of vector candidates to pull before reranking",
    )
    rerank: bool = Field(default=True, description="Enable post-retrieval reranking")
    source_type: SourceType | None = Field(
        default=None,
        description="Optional filter by source category",
    )
    sources: list[str] | None = Field(
        default=None,
        description="Optional allow-list of source labels to query",
    )


class CandidateChunk(BaseModel):
    id: str
    chunk_id: str
    source: str
    source_type: str
    source_id: str
    text: str
    vector_score: float
    vector_rank: int
    score: float


class SourceChunk(CandidateChunk):
    lexical_overlap: float = 0.0
    rerank_score: float
    rerank_rank: int
    rank_delta: int = 0


class RagTimingsMs(BaseModel):
    embed: float
    retrieve: float
    rerank: float
    generate: float


class RagResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    candidates: list[CandidateChunk] = Field(default_factory=list)
    rerank_enabled: bool = True
    timings_ms: RagTimingsMs


class DocumentSummary(BaseModel):
    source: str
    source_type: str = "local"
    source_id: str = ""
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]
    total_chunks: int


class DeleteDocumentResponse(BaseModel):
    source: str
    deleted_chunks: int


# ENDPOINTS
@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    settings = get_settings()
    client: genai.Client = request.app.state.genai_client

    try:
        response = await client.aio.models.generate_content(
            model=settings.gemini_model,
            contents=payload.message,
        )
    except Exception as exc:
        raise _upstream_error(exc, "LLM request") from exc

    if not response.text:
        raise HTTPException(
            status_code=502, detail="Empty response received from model"
        )

    return ChatResponse(
        reply=response.text,
        session_id=payload.session_id,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
    _enforce_rate_limit(request, "/ingest")

    client: genai.Client = request.app.state.genai_client
    store: LocalVectorStore = request.app.state.vector_store

    content = payload.text
    source_label = payload.source
    resolved_type = payload.source_type

    if payload.file_path:
        target = Path(payload.file_path)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=400, detail="File not found")
        content = target.read_text(encoding="utf-8")
        if payload.source == "inline":
            source_label = target.name
        if resolved_type is None:
            resolved_type = "local"

    if not content or not content.strip():
        raise HTTPException(
            status_code=400, detail="Provide non-empty text or file_path"
        )

    _validate_ingest_size(content, payload.chunk_size, payload.chunk_overlap)

    try:
        added = await store.add_text(
            client=client,
            text=content,
            source=source_label,
            source_type=resolved_type,
            source_id=payload.source_id,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except Exception as exc:
        raise _upstream_error(exc, "Ingestion") from exc

    return IngestResponse(
        source=source_label,
        chunks_added=added,
        total_chunks=len(store.records),
    )


@app.post("/rag", response_model=RagResponse)
async def rag(payload: RagRequest, request: Request) -> RagResponse:
    _enforce_rate_limit(request, "/rag")

    settings = get_settings()
    client: genai.Client = request.app.state.genai_client
    store: LocalVectorStore = request.app.state.vector_store

    try:
        result = await answer_with_rag(
            client=client,
            store=store,
            model=settings.gemini_model,
            fallback_model=settings.gemini_fallback_model,
            question=payload.question,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            rerank=payload.rerank,
            source_type=payload.source_type,
            sources=payload.sources,
        )
    except Exception as exc:
        raise _upstream_error(exc, "RAG query") from exc

    return RagResponse(**result)


# GET DOCUMENTS
@app.get("/documents", response_model=DocumentsResponse)
def list_documents(
    request: Request,
    source_type: SourceType | None = None,
) -> DocumentsResponse:
    vector_store = request.app.state.vector_store
    docs = vector_store.list_sources(source_type=source_type)
    return DocumentsResponse(
        documents=[DocumentSummary(**doc) for doc in docs],
        total_chunks=len(vector_store.records),
    )


# DELETE DOCUMENTS based on SOURCE
@app.delete("/documents/{source:path}", response_model=DeleteDocumentResponse)
def delete_document(source: str, request: Request) -> DeleteDocumentResponse:
    vector_store = request.app.state.vector_store
    removed = vector_store.delete_by_source(source)
    if removed == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No documents found for source '{source}'.",
        )
    return DeleteDocumentResponse(source=source, deleted_chunks=removed)
