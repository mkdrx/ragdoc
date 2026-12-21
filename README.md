# RAGDoc

**A retrieval-inspection workbench for RAG: see *why* a chunk was retrieved, not just *what* the model answered.**

Most RAG demos are a black box: a question goes in, an answer comes out. RAGDoc exposes every stage in between. For each query it shows the vector candidates, how a hybrid reranker reorders them, the score behind each move, and how long each stage took. You can compare **Vector Only** and **Hybrid Rerank** side by side on the same question.

Built with **FastAPI**, **Google Gemini** (embeddings and generation), and a **React + TypeScript** frontend.


[![CI](https://github.com/mkdrx/ragdoc/actions/workflows/ci.yml/badge.svg)](https://github.com/mkdrx/ragdoc/actions/workflows/ci.yml)

<!-- Live demo: add the Vercel URL here after deploying. -->

![RAGDoc comparing Vector Only and Hybrid Rerank on the same question](docs/media/demo.gif)

Full-page screenshots: [Vector Only](docs/media/ask-vector-only.png) · [Hybrid Rerank](docs/media/ask-hybrid-rerank.png) · [Indexed documents](docs/media/check-docs.png)

### Try this first

Open **Ask a Question** and pick *"How does the Infinity Saga differ from the Multiverse Saga?"*. Ask it with **Vector Only**, then with **Hybrid Rerank**. Reranking pulls the chunk that vector search ranked **#4** up to **#1**, and the source card shows the lexical overlap score that caused the move. In the demo, a `rerank: vec #4 → #1` badge marks every question where reranking brings in a chunk vector search missed.

---

## What it does

| Feature | Details |
| --- | --- |
| **Ingest** | Upload `.md`/`.txt` files. Text is split into overlapping chunks that end on paragraph, line or word boundaries (never mid-word, and no text is skipped), embedded in batches, and stored with source metadata. |
| **Deduplication** | Each document gets a SHA-256 content hash, so re-ingesting the same file is a no-op (`chunks_added: 0`). |
| **Vector retrieval** | Cosine similarity over `gemini-embedding-001` vectors pulls `candidate_k` candidates. |
| **Hybrid rerank** | A zero-cost reranker blends cosine similarity (75%) with query-term overlap (25%). This surfaces exact names, dates and terms that pure embeddings can underweight. |
| **Rank telemetry** | Every source reports `vector_rank`, `rerank_rank`, `rank_delta`, `lexical_overlap` and `rerank_score`. |
| **Stage timings** | `embed`, `retrieve`, `rerank` and `generate` latency in ms for every query. |
| **Grounded answers** | The prompt restricts the model to the retrieved snippets and tells it to say "I don't know" rather than guess. |
| **Resilience** | Async exponential backoff with jitter on 429/5xx, plus an optional fallback model. Embedding waits out free-tier quota limits using Gemini's retry hint, and quota errors reach clients as `429` with `Retry-After`. |
| **Guardrails** | Per-IP rate limits on `/ingest` and `/rag`, plus caps on document size and chunk count. |

## How it works

```mermaid
flowchart LR
    A[.md / .txt] --> B[Chunk<br/>overlap + boundaries]
    B --> C[SHA-256 dedupe]
    C --> D[Batch embed<br/>gemini-embedding-001]
    D --> E[(JSON vector index)]

    Q[Question] --> F[Embed query]
    F --> G[Cosine search<br/>top candidate_k]
    E --> G
    G --> H{Rerank?}
    H -- yes --> I[Lexical blend rerank]
    H -- no --> J[Keep vector order]
    I --> K[Top-k context]
    J --> K
    K --> L[Gemini generate<br/>retry + fallback]
    L --> M[Answer + ranks + timings]
```

## Design decisions

- **Local JSON vector store instead of a vector DB.** At this scale (hundreds of chunks), a brute-force cosine scan takes well under a millisecond and keeps the whole pipeline readable. Swapping in pgvector or Chroma only touches `rag/store.py`.
- **Lexical-blend reranker instead of a cross-encoder.** It costs no API calls and no extra model. Because it is deterministic, rank changes are easy to explain: the UI shows the overlap score that caused each move.
- **Retrieval and reranking are separate steps.** The API returns both the raw candidates and the reranked sources, so the effect of reranking is visible rather than assumed.
- **Batched embeddings (64 per call).** These stay under Gemini's 100-item batch limit, which otherwise causes ingestion failures on larger documents.

## Project structure

```
src/ragdoc/
├── main.py            # FastAPI app, endpoints, rate limiting, validation
├── cli.py             # `ragdoc` command that starts the API server
├── config.py          # Settings loaded from .env
└── rag/
    ├── store.py       # Chunking, hashing, batched embeddings, vector search
    └── pipeline.py    # Reranker, prompt, retry/fallback generation
tests/                 # pytest suite with a fake Gemini client (no API key needed)
web/                   # React + TypeScript + Vite workbench (+ static demo mode)
web/public/            # Sample docs: World War II, tourism in Europe, MCU phases
eval/                  # Retrieval benchmark, question set and latest results
scripts/               # record_demo.py: captures responses for the hosted demo
data/                  # Benchmark notes corpus and the local vector index
docs/media/            # README screenshots and GIF
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness check |
| `POST` | `/ingest` | Chunk, embed and index text |
| `POST` | `/rag` | Retrieve, optionally rerank, and answer, with full telemetry |
| `GET` | `/documents` | List indexed sources and chunk counts |
| `DELETE` | `/documents/{source}` | Remove a source from the index |
| `POST` | `/chat` | Plain LLM chat (no retrieval) |

Interactive docs are at `http://127.0.0.1:8000/docs` once the server is running.

<details>
<summary>Example <code>/rag</code> response (trimmed, illustrative values)</summary>

```json
{
  "answer": "...",
  "rerank_enabled": true,
  "sources": [
    {
      "chunk_id": "the_origins_and_outbreak_of_world_war_ii.md:7",
      "vector_rank": 3,
      "rerank_rank": 1,
      "rank_delta": 2,
      "vector_score": 0.7412,
      "lexical_overlap": 0.6667,
      "rerank_score": 0.7226
    }
  ],
  "timings_ms": { "embed": 212.4, "retrieve": 0.9, "rerank": 0.13, "generate": 1184.0 }
}
```
</details>

## Running locally

**Requirements:** Python 3.12+ with [uv](https://docs.astral.sh/uv/), Node.js 20+, and a free [Gemini API key](https://aistudio.google.com/apikey).

1. Create a `.env` file in the project root:

   ```env
   GEMINI_API_KEY=your-key-here
   # Optional
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_FALLBACK_MODEL=
   ```

2. Start the backend:

   ```bash
   uv sync
   uv run ragdoc --reload        # or: uv run fastapi dev src/ragdoc/main.py
   ```

3. Start the frontend in a second terminal:

   ```bash
   cd web
   npm install
   npm run dev
   ```

4. Open `http://localhost:5173`, click **Load Sample Docs** (World War II, tourism in Europe, and the MCU phases), then ask a question with **Vector Only** and with **Hybrid Rerank** to compare the rankings.

## Tests

```bash
uv run pytest        # 47 tests, about a second, no API key or network
uv run ruff check . && uv run ruff format --check .
cd web && npm run lint
```

The tests replace Gemini with a fake client whose embeddings are bag-of-words vectors, so retrieval results are deterministic. They cover chunking (including a regression test that no text is ever skipped), cosine similarity, deduplication, the hybrid reranker, retry and fallback logic, quota handling, and every API endpoint. [CI](.github/workflows/ci.yml) runs the same checks plus both frontend builds on every push and pull request.

## Benchmark: does reranking help?

[`eval/benchmark.py`](eval/benchmark.py) runs the 16 questions in [`eval/questions.json`](eval/questions.json) through both strategies and measures where the first relevant chunk lands. It reports Hit@1, Hit@3 and MRR (mean reciprocal rank), plus whether the top chunk came from the right source.

A chunk counts as relevant when it comes from the question's expected source and contains at least two of its expected keywords.

```bash
# First run: index any missing corpus files (notes.md + the 3 sample docs)
# into a separate benchmark index, so your app's document list stays clean.
uv run python eval/benchmark.py --index eval/.cache/benchmark_index.json --ingest
# Later runs: 0 API calls
uv run python eval/benchmark.py --index eval/.cache/benchmark_index.json
```

It's built to be cheap on the Gemini free tier:
- Reranking runs locally and costs nothing.
- Each question needs one query embedding, cached in `eval/.cache/`, so later runs make no API calls.
- Answer generation is skipped unless you pass `--generate`.

Results are written to [`eval/results.md`](eval/results.md). Latest run (230 chunks across 4 documents, `candidate_k=6`):

| Strategy | Hit@1 | Hit@3 | MRR | Top-1 source accuracy |
| --- | --- | --- | --- | --- |
| Vector Only | 0.88 | 1.00 | 0.927 | 1.00 |
| Hybrid Rerank | 0.81 | 1.00 | 0.896 | 1.00 |

**What this shows:** on this corpus, the lexical blend does **not** beat plain vector search overall. Both strategies always put a relevant chunk in the top 3 and always pick the right document. Reranking helps when the question uses the document's exact terms: q6 ("Article 231 of the Treaty of Versailles") moves from rank 2 to rank 1. It hurts when the question paraphrases the text: q1 and q3 ask about the RAG notes in different words from the notes themselves and drop from rank 1 to rank 2. With only 16 questions these numbers are directional, and I haven't tuned the 75/25 weights to the question set, since that would overfit. A cross-encoder reranker, which scores meaning instead of word overlap, is the natural next comparison.

## Hosted demo (no backend)

The public demo is a static build of the frontend. In demo mode (`VITE_DEMO_MODE=true`), the app reads real responses recorded from a local run instead of calling the API. Visitors can't use up the Gemini quota or delete documents, and hosting is free.

```bash
# 1. With the backend running and the sample docs ingested, record responses
#    (3 preset questions per sample doc, 2 generation calls each: 18 in total,
#    paced to stay under the free tier's 15 requests per minute):
uv run python scripts/record_demo.py

# 2. Preview the demo locally:
cd web && npm run dev:demo
```

On Vercel, set the project's root directory to `web/`. [`web/vercel.json`](web/vercel.json) already runs `npm run build:demo`.

## Verified baseline

- The sample docs ingest into **34**, **25** and **30 chunks**. Re-ingesting returns `chunks_added: 0`, which confirms deduplication works.
- In the recorded demo, all 18 answers (9 questions × 2 modes) are grounded in chunks from the correct document, and reranking changes the top 3 in 7 of the 9 questions.
- Reranking adds about **0.15 ms** per query, compared with ~250 ms for the query embedding and ~0.6–5 s for generation.
- An earlier version of the chunker silently skipped 7–12% of every document's text whenever a chunk was cut at a paragraph break. Fixing it is what made the MCU question about *Iron Man*'s lead actor answerable; a regression test now guards it.

## Limitations

These are honest constraints of a portfolio-scale project:

- The vector index is a single JSON file, rewritten on each ingest. It is not built for concurrent writers or large corpora.
- Rate limiting is in-memory and per process.
- The reranker is lexical, so it helps with exact-term queries and can hurt paraphrased ones (see the benchmark above).
- The benchmark has 16 questions, enough to show direction but not statistical significance.
- On the Gemini free tier, large documents ingest slowly: embedding is limited to 100 requests per minute, and ingestion waits out the limit instead of failing.
