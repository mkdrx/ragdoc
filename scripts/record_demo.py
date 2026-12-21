"""Record real API responses for the frontend's static demo mode.

Run this once against your LOCAL backend. It saves the /documents listing and,
for each preset question, the /rag response with rerank off AND on, into
web/public/demo/. The Vercel build (VITE_DEMO_MODE) serves those files instead
of calling an API, so the public demo costs nothing and needs no backend.

Cost: 2 generation calls per question (Vector Only + Hybrid Rerank).
The default 9 questions (3 per sample doc) = 18 calls, inside the Gemini free tier.

Usage (backend running on :8000, sample docs already ingested):
  uv run python scripts/record_demo.py
  uv run python scripts/record_demo.py --ids q6 q7 q9
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "eval" / "questions.json"
OUT_DIR = ROOT / "web" / "public" / "demo"
# Sample docs served from web/public; keep in sync with SAMPLE_DOCS in web/src/api.ts.
SAMPLE_SOURCES = (
    "the_origins_and_outbreak_of_world_war_ii.md",
    "tourism_in_europe.md",
    "marvel_cinematic_universe_phases.md",
)
# Preset questions for the hosted demo: 3 per sample doc, mixing categories.
DEFAULT_IDS = ("q6", "q9", "q10", "q11", "q12", "q13", "q14", "q15", "q16")


def request_json(
    base_url: str, path: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    """GET (or POST when payload is given), retrying politely on 429."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    for attempt in range(4):
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 3:
                wait = int(exc.headers.get("Retry-After", "10"))
                print(f"    rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            body = exc.read().decode("utf-8", errors="replace")
            raise SystemExit(f"{path} failed with {exc.code}: {body}") from exc
    raise SystemExit(f"{path} kept hitting the rate limit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record demo-mode responses.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Question ids from eval/questions.json (default: 3 per sample doc)",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=6)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    try:
        documents = request_json(base_url, "/documents")
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"Could not reach {base_url}. Start the backend first:\n"
            "  uv run fastapi dev src/ragdoc/main.py"
        ) from exc

    indexed = {d["source"] for d in documents["documents"]}
    all_questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    wanted_ids = set(args.ids or DEFAULT_IDS)
    chosen = [q for q in all_questions if q["id"] in wanted_ids]
    # Group by sample doc (in SAMPLE_SOURCES order) so the UI lists them by theme.
    order = {source: i for i, source in enumerate(SAMPLE_SOURCES)}
    chosen.sort(key=lambda q: order.get(q.get("expected_source", ""), len(order)))

    not_indexed = sorted({q["expected_source"] for q in chosen} - indexed)
    if not_indexed:
        raise SystemExit(
            f"Not indexed on the backend: {', '.join(not_indexed)}. "
            "Ingest it first (e.g. 'Load Sample Docs' in the UI)."
        )
    if not chosen:
        raise SystemExit("No questions selected.")

    print(f"Recording {len(chosen)} questions x 2 modes = {len(chosen) * 2} /rag calls")
    recorded: list[dict[str, Any]] = []
    for q in chosen:
        print(f"  {q['id']}: {q['question']}")
        responses: dict[str, Any] = {}
        for mode, rerank in (("vector", False), ("rerank", True)):
            responses[mode] = request_json(
                base_url,
                "/rag",
                {
                    "question": q["question"],
                    "top_k": args.top_k,
                    "candidate_k": args.candidate_k,
                    "rerank": rerank,
                },
            )
            # Free tier allows 15 generation requests per minute.
            time.sleep(4.5)
        recorded.append(
            {
                "id": q["id"],
                "question": q["question"],
                "category": q.get("category", ""),
                "source": q.get("expected_source", ""),
                "responses": responses,
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "documents.json").write_text(
        json.dumps(documents, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    bundle = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "questions": recorded,
    }
    (OUT_DIR / "rag.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {OUT_DIR.relative_to(ROOT)}/documents.json and rag.json")


if __name__ == "__main__":
    main()
