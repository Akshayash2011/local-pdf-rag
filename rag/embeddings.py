"""Turns text into vectors (lists of numbers). The agent only uses `Embedder.embed`."""
from abc import ABC, abstractmethod

import httpx


class EmbeddingError(RuntimeError):
    """Anything that stops us getting vectors from the embedding model."""


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the same order."""

    # Some models embed stored text and questions differently; override these two for them.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


class FakeEmbedder(Embedder):
    """For tests: you decide each text's vector."""

    def __init__(self, vectors: dict[str, list[float]]):
        self._vectors = vectors

    def embed(self, texts):
        try:
            return [self._vectors[t] for t in texts]
        except KeyError as e:
            raise EmbeddingError(f"FakeEmbedder does not know the text {e.args[0]!r}") from e


class OllamaEmbedder(Embedder):
    def __init__(self, model="nomic-embed-text", base_url="http://localhost:11434",
                 timeout=120, client=None):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.client = client or httpx.Client()
        # nomic-embed-text is trained to expect these task prefixes
        nomic = model.startswith("nomic-embed-text")
        self.document_prefix = "search_document: " if nomic else ""
        self.query_prefix = "search_query: " if nomic else ""

    def embed_documents(self, texts):
        return self.embed([self.document_prefix + t for t in texts])

    def embed_query(self, text):
        return self.embed([self.query_prefix + text])[0]

    def embed(self, texts):
        if not texts:                                  # nothing to embed: skip the network
            return []
        payload = {"model": self.model, "input": texts}
        try:
            reply = self.client.post(f"{self.base_url}/api/embed", json=payload, timeout=self.timeout)
            reply.raise_for_status()
            vectors = reply.json()["embeddings"]
        except httpx.ConnectError as e:
            raise EmbeddingError("cannot reach Ollama: is it running? try `ollama serve`") from e
        except httpx.TimeoutException as e:
            raise EmbeddingError(f"Ollama timed out after {self.timeout}s") from e
        except httpx.HTTPStatusError as e:
            raise EmbeddingError(
                f"Ollama returned {e.response.status_code}: {e.response.text[:200]} "
                f"(model missing? try `ollama pull {self.model}`)") from e
        except (KeyError, ValueError, TypeError) as e:
            raise EmbeddingError("unexpected reply from Ollama") from e
        if len(vectors) != len(texts):                 # one vector per text, or something is wrong
            raise EmbeddingError("unexpected reply from Ollama: wrong number of vectors")
        return vectors