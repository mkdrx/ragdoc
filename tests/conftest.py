"""Shared fixtures: a fake Gemini client so tests need no API key or network."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ragdoc.rag.store import LocalVectorStore

# Fixed vocabulary for bag-of-words embeddings: texts that share words get
# similar vectors, which makes retrieval results predictable in tests.
VOCAB = [
    "paris",
    "france",
    "tower",
    "rome",
    "italy",
    "colosseum",
    "berlin",
    "germany",
    "wall",
    "museum",
    "travel",
    "history",
]


def fake_embed(text: str) -> list[float]:
    words = re.findall(r"[a-z]+", text.lower())
    vec = [float(words.count(term)) for term in VOCAB]
    # Small constant so no vector is all zeros.
    return [*vec, 0.01]


class FakeModels:
    def __init__(self, answer: str = "Fake answer.") -> None:
        self.answer = answer
        self.embed_calls: list[list[str]] = []
        self.generate_calls: list[dict[str, Any]] = []

    async def embed_content(self, model: str, contents: list[str]) -> Any:
        self.embed_calls.append(list(contents))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=fake_embed(t)) for t in contents]
        )

    async def generate_content(self, model: str, contents: str) -> Any:
        self.generate_calls.append({"model": model, "contents": contents})
        return SimpleNamespace(text=self.answer)


class FakeClient:
    """Mimics the parts of google.genai.Client that RAGDoc uses."""

    def __init__(self, answer: str = "Fake answer.") -> None:
        self.models = FakeModels(answer)
        self.aio = SimpleNamespace(models=self.models)


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def index_path(tmp_path: Path) -> Path:
    return tmp_path / "vector_index.json"


@pytest.fixture
def store(index_path: Path) -> LocalVectorStore:
    return LocalVectorStore(index_path)
