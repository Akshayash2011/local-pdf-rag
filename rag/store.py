"""Remembers chunks as vectors and finds the ones closest in meaning to a question."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk
from .embeddings import Embedder


def cosine(a, b) -> float:
    """1.0 = same direction (same meaning), 0 = unrelated, -1 = opposite."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    dot = sum(x * y for x, y in zip(a, b))
    size = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / size if size else 0.0           # all-zero vector: avoid dividing by zero


@dataclass(frozen=True)
class Hit:
    score: float
    chunk: Chunk


class VectorStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    def __len__(self):
        return len(self._chunks)

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed_documents([c.text for c in chunks])    # one call for all chunks
        self._chunks.extend(chunks)
        self._vectors.extend(vectors)

    def search(self, question: str, k: int = 3, min_score: float = 0.0) -> list[Hit]:
        if k <= 0:
            raise ValueError("k must be positive")
        if not self._chunks:
            return []
        q = self.embedder.embed_query(question)
        hits = [Hit(cosine(q, v), c) for v, c in zip(self._vectors, self._chunks)]
        hits.sort(key=lambda h: h.score, reverse=True)             # best first
        return [h for h in hits[:k] if h.score >= min_score]

    def save(self, path) -> None:
        data = {
            "chunks": [{"text": c.text, "pages": list(c.pages)} for c in self._chunks],
            "vectors": self._vectors,
        }
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path, embedder: Embedder) -> "VectorStore":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            data = json.loads(path.read_text())
            chunks = [Chunk(c["text"], tuple(c["pages"])) for c in data["chunks"]]
            vectors = data["vectors"]
            if len(chunks) != len(vectors):
                raise ValueError
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path.name} is not a valid store file") from e
        store = cls(embedder)
        store._chunks, store._vectors = chunks, vectors
        return store