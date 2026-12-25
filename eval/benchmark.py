"""Retrieval benchmark: Vector Only vs Hybrid Rerank.

Runs in-process against the local vector index (no server needed) and measures
how well each ranking strategy puts a relevant chunk near the top.

Cost model (Gemini free tier friendly):
  * Reranking is pure Python: free.
  * Each question needs ONE query embedding. Embeddings are cached in
    eval/.cache/, so every run after the first makes zero API calls.
  * Answer generation is skipped unless you pass --generate.

Relevance: a chunk counts as relevant when it comes from the question's
`expected_source` AND contains at least `--min-keywords` of its
`expected_keywords` (case-insensitive substring match). Questions may instead
list `relevant_chunk_ids` explicitly, which takes precedence.

Usage:
  uv run python eval/benchmark.py                # retrieval metrics only
  uv run python eval/benchmark.py --ingest       # index missing corpus files first
  uv run python eval/benchmark.py --generate     # also score generated answers (costly)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from pydantic import ValidationError

from ragdoc.config import PROJECT_ROOT, get_settings
from ragdoc.rag.pipeline import answer_with_rag, lexical_blend_rerank
from ragdoc.rag.store import LocalVectorStore

EVAL_DIR = Path(__file__).parent
QUESTIONS_PATH = EVAL_DIR / "questions.json"
CACHE_PATH = EVAL_DIR / ".cache" / "query_embeddings.json"
RESULTS_PATH = EVAL_DIR / "results.md"

# Where --ingest looks for an expected_source file that isn't indexed yet.
CORPUS_DIRS = [PROJECT_ROOT / "data", PROJECT_ROOT / "web" / "public"]

STRATEGIES = ("vector", "rerank")
STRATEGY_LABELS = {"vector": "Vector Only", "rerank": "Hybrid Rerank"}


# ---------------------------------------------------------------- embeddings


class EmbeddingCache:
    """Disk cache for query embeddings, keyed by model + question text."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, list[float]] = {}
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def key(model: str, text: str) -> str:
        digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]
        return f"{model}:{digest}"

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data), encoding="utf-8")


async def embed_questions(
    client: genai.Client | None,
    store: LocalVectorStore,
    questions: list[str],
    cache: EmbeddingCache,
) -> tuple[list[list[float]], int]:
    """Return one vector per question, embedding only cache misses (one batch)."""
    keys = [cache.key(store.embedding_model, q) for q in questions]
    missing = [q for q, k in zip(questions, keys) if k not in cache.data]

    if missing:
        if client is None:
            raise RuntimeError(
                f"{len(missing)} question embeddings are not cached and no API "
                "client is available. Set GEMINI_API_KEY."
            )
        vectors = await store.embed_texts(client, missing)
        for q, vec in zip(missing, vectors):
            cache.data[cache.key(store.embedding_model, q)] = vec
        cache.save()

    return [cache.data[k] for k in keys], len(missing)


# ------------------------------------------------------------------- scoring


def is_relevant(chunk: dict[str, Any], item: dict[str, Any], min_keywords: int) -> bool:
    explicit = item.get("relevant_chunk_ids")
    if explicit:
        return chunk.get("chunk_id") in explicit or chunk.get("id") in explicit

    if item.get("expected_source") and chunk.get("source") != item["expected_source"]:
        return False

    keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
    if not keywords:
        return True
    text = chunk.get("text", "").lower()
    hits = sum(1 for kw in keywords if kw in text)
    return hits >= min(min_keywords, len(keywords))


def first_relevant_rank(
    ranked: list[dict[str, Any]], item: dict[str, Any], min_keywords: int
) -> int | None:
    for rank, chunk in enumerate(ranked, start=1):
        if is_relevant(chunk, item, min_keywords):
            return rank
    return None


@dataclass
class StrategyStats:
    ranks: list[int | None] = field(default_factory=list)
    source_top1: list[bool] = field(default_factory=list)

    def hit_at(self, k: int) -> float:
        if not self.ranks:
            return 0.0
        return sum(1 for r in self.ranks if r is not None and r <= k) / len(self.ranks)

    def mrr(self) -> float:
        if not self.ranks:
            return 0.0
        return sum(1 / r for r in self.ranks if r is not None) / len(self.ranks)

    def source_accuracy(self) -> float:
        if not self.source_top1:
            return 0.0
        return sum(self.source_top1) / len(self.source_top1)


# -------------------------------------------------------------------- ingest


async def ingest_missing_sources(
    client: genai.Client, store: LocalVectorStore, questions: list[dict[str, Any]]
) -> None:
    indexed = {r.get("source") for r in store.records}
    needed = sorted(
        {q["expected_source"] for q in questions if q.get("expected_source")}
    )

    for source in needed:
        if source in indexed:
            continue
        path = next((d / source for d in CORPUS_DIRS if (d / source).is_file()), None)
        if path is None:
            print(f"  ! {source}: not indexed and not found in {CORPUS_DIRS}")
            continue
        added = await store.add_text(
            client=client,
            text=path.read_text(encoding="utf-8"),
            source=source,
            source_type="local",
            source_id=source,
        )
        print(f"  + indexed {source}: {added} chunks")


# ---------------------------------------------------------------------- main


def fmt_rank(rank: int | None) -> str:
    return "-" if rank is None else str(rank)


def build_report(
    questions: list[dict[str, Any]],
    per_question: list[dict[str, int | None]],
    stats: dict[str, StrategyStats],
    candidate_k: int,
    min_keywords: int,
    total_chunks: int,
) -> str:
    lines = [
        "# Retrieval benchmark: Vector Only vs Hybrid Rerank",
        "",
        (
            f"{len(questions)} questions | {total_chunks} indexed chunks | "
            f"candidate_k={candidate_k} | relevance = expected source + "
            f">= {min_keywords} expected keywords in the chunk"
        ),
        "",
        "| Strategy | Hit@1 | Hit@3 | MRR | Top-1 source accuracy |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in STRATEGIES:
        s = stats[name]
        lines.append(
            f"| {STRATEGY_LABELS[name]} | {s.hit_at(1):.2f} | {s.hit_at(3):.2f} | "
            f"{s.mrr():.3f} | {s.source_accuracy():.2f} |"
        )

    wordings = sorted({q["wording"] for q in questions if q.get("wording")})
    if wordings:
        lines += [
            "",
            (
                "By question wording (`direct` reuses the document's terms, "
                "`paraphrase` avoids them):"
            ),
            "",
            "| Wording | Questions | Strategy | Hit@1 | Hit@3 | MRR |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    for wording in wordings:
        for name in STRATEGIES:
            subset = StrategyStats(
                ranks=[
                    ranks[name]
                    for item, ranks in zip(questions, per_question)
                    if item.get("wording") == wording
                ]
            )
            lines.append(
                f"| {wording} | {len(subset.ranks)} | {STRATEGY_LABELS[name]} | "
                f"{subset.hit_at(1):.2f} | {subset.hit_at(3):.2f} | "
                f"{subset.mrr():.3f} |"
            )

    lines += [
        "",
        "First relevant rank per question (lower is better, `-` = not in candidates):",
        "",
        "| ID | Category | Vector | Rerank | Change |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item, ranks in zip(questions, per_question):
        v, r = ranks["vector"], ranks["rerank"]
        if v is not None and r is not None and v != r:
            change = f"{'+' if v > r else ''}{v - r}"
        elif v is None and r is not None:
            change = "found"
        elif v is not None and r is None:
            change = "lost"
        else:
            change = "0"
        lines.append(
            f"| {item['id']} | {item.get('category', '')} | {fmt_rank(v)} | "
            f"{fmt_rank(r)} | {change} |"
        )
    return "\n".join(lines) + "\n"


async def run(args: argparse.Namespace) -> int:
    questions: list[dict[str, Any]] = json.loads(
        QUESTIONS_PATH.read_text(encoding="utf-8")
    )

    settings = None
    try:
        settings = get_settings()
    except ValidationError:
        # No .env / GEMINI_API_KEY: still fine if every embedding is cached.
        print("GEMINI_API_KEY not set; using cached embeddings only.")

    index_path = (
        Path(args.index)
        if args.index
        else (
            settings.vector_index_path
            if settings
            else PROJECT_ROOT / "data" / "vector_index.json"
        )
    )
    store = LocalVectorStore(index_path)
    client = genai.Client(api_key=settings.gemini_api_key) if settings else None

    try:
        if args.ingest:
            if client is None:
                print("--ingest needs GEMINI_API_KEY.", file=sys.stderr)
                return 2
            print("Checking corpus...")
            await ingest_missing_sources(client, store, questions)

        if not store.records:
            print("Index is empty. Run with --ingest first.", file=sys.stderr)
            return 2

        cache = EmbeddingCache(CACHE_PATH)
        vectors, embedded = await embed_questions(
            client, store, [q["question"] for q in questions], cache
        )
        print(
            f"Query embeddings: {embedded} new API call(s), "
            f"{len(questions) - embedded} from cache"
        )

        stats = {name: StrategyStats() for name in STRATEGIES}
        per_question: list[dict[str, int | None]] = []

        for item, vec in zip(questions, vectors):
            candidates = store.search_by_vector(vec, top_k=args.candidate_k)
            rankings = {
                "vector": candidates,
                "rerank": lexical_blend_rerank(item["question"], candidates),
            }
            ranks: dict[str, int | None] = {}
            for name, ranked in rankings.items():
                rank = first_relevant_rank(ranked, item, args.min_keywords)
                ranks[name] = rank
                stats[name].ranks.append(rank)
                top_source = ranked[0]["source"] if ranked else None
                stats[name].source_top1.append(
                    top_source == item.get("expected_source")
                )
            per_question.append(ranks)

        report = build_report(
            questions,
            per_question,
            stats,
            args.candidate_k,
            args.min_keywords,
            len(store.records),
        )

        missing_sources = sorted(
            {q["expected_source"] for q in questions if q.get("expected_source")}
            - {r.get("source") for r in store.records}
        )
        if missing_sources:
            report += (
                f"\n> Warning: not indexed: {', '.join(missing_sources)}. "
                "Questions for these sources can't be answered; run with --ingest.\n"
            )

        if args.generate:
            report += await score_generation(client, store, questions, settings)

        print()
        print(report)
        RESULTS_PATH.write_text(report, encoding="utf-8")
        print(f"Saved to {RESULTS_PATH.relative_to(PROJECT_ROOT)}")
        return 0
    finally:
        if client is not None:
            await client.aio.aclose()


async def score_generation(
    client: genai.Client | None,
    store: LocalVectorStore,
    questions: list[dict[str, Any]],
    settings: Any,
) -> str:
    """Optional: generate answers with rerank on and check expected keywords."""
    if client is None or settings is None:
        return "\n> --generate skipped: GEMINI_API_KEY not set.\n"

    print(f"Generating {len(questions)} answers (uses generation quota)...")
    lines = [
        "",
        "## Answer keyword coverage (Hybrid Rerank, generated)",
        "",
        "| ID | Keywords matched | Generate ms |",
        "| --- | --- | --- |",
    ]
    total_ratio = 0.0
    for item in questions:
        result = await answer_with_rag(
            client=client,
            store=store,
            model=settings.gemini_model,
            fallback_model=settings.gemini_fallback_model,
            question=item["question"],
            top_k=3,
            candidate_k=6,
            rerank=True,
        )
        answer = result["answer"].lower()
        keywords = item.get("expected_keywords", [])
        matched = sum(1 for kw in keywords if kw.lower() in answer)
        ratio = matched / len(keywords) if keywords else 1.0
        total_ratio += ratio
        lines.append(
            f"| {item['id']} | {matched}/{len(keywords)} | "
            f"{result['timings_ms']['generate']:.0f} |"
        )
    avg = total_ratio / len(questions) if questions else 0.0
    lines.append("")
    lines.append(f"Average keyword coverage: {avg:.0%}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidate-k", type=int, default=6)
    parser.add_argument("--min-keywords", type=int, default=2)
    parser.add_argument(
        "--index", help="Path to a vector index JSON (default: from config)"
    )
    parser.add_argument(
        "--ingest", action="store_true", help="Index missing corpus files"
    )
    parser.add_argument(
        "--generate", action="store_true", help="Also score generated answers"
    )
    args = parser.parse_args()
    if args.candidate_k < 1 or args.min_keywords < 1:
        parser.error("--candidate-k and --min-keywords must be >= 1")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
