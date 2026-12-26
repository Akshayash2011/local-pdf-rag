"""Step 4: write rag/embeddings.py until these pass.   pytest tests/test_4_embeddings.py"""
import json

import httpx
import pytest

from rag.embeddings import Embedder, EmbeddingError, FakeEmbedder, OllamaEmbedder


def test_embedder_cannot_be_used_directly():
    with pytest.raises(TypeError):
        Embedder()


def test_embedding_error_is_a_runtime_error():
    assert issubclass(EmbeddingError, RuntimeError)


# ---- FakeEmbedder -----------------------------------------------------------
def test_fake_returns_the_vector_for_each_text_in_order():
    fake = FakeEmbedder({"cat": [1.0, 0.0], "dog": [0.0, 1.0]})
    assert isinstance(fake, Embedder)
    assert fake.embed(["dog", "cat"]) == [[0.0, 1.0], [1.0, 0.0]]


def test_fake_raises_for_a_text_it_does_not_know():
    with pytest.raises(EmbeddingError, match="fish"):
        FakeEmbedder({"cat": [1.0]}).embed(["fish"])


# ---- OllamaEmbedder (fake network) --------------------------------------------
def client_returning(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def vectors(*rows):
    def handler(request):
        return httpx.Response(200, json={"embeddings": list(rows)})
    return handler


def test_returns_one_vector_per_text():
    emb = OllamaEmbedder(client=client_returning(vectors([1.0, 2.0], [3.0, 4.0])))
    assert emb.embed(["a", "b"]) == [[1.0, 2.0], [3.0, 4.0]]


def test_is_an_embedder():
    assert isinstance(OllamaEmbedder(client=client_returning(vectors())), Embedder)


def test_sends_model_and_all_texts_in_one_request():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[0.1], [0.2]]})

    OllamaEmbedder(model="nomic-embed-text", client=client_returning(handler)).embed(["a", "b"])
    assert seen["url"].endswith("/api/embed")
    assert seen["body"] == {"model": "nomic-embed-text", "input": ["a", "b"]}


def test_empty_list_returns_empty_without_calling_ollama():
    def handler(request):
        raise AssertionError("should not call the network")

    assert OllamaEmbedder(client=client_returning(handler)).embed([]) == []


def test_ollama_not_running_gives_a_helpful_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(EmbeddingError, match="ollama serve"):
        OllamaEmbedder(client=client_returning(handler)).embed(["a"])


def test_timeout_becomes_embedding_error():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(EmbeddingError, match="timed out"):
        OllamaEmbedder(client=client_returning(handler)).embed(["a"])


def test_missing_model_tells_you_to_pull_it():
    def handler(request):
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(EmbeddingError, match="404"):
        OllamaEmbedder(client=client_returning(handler)).embed(["a"])


def test_unexpected_reply_shape_becomes_embedding_error():
    def handler(request):
        return httpx.Response(200, json={"something": "else"})

    with pytest.raises(EmbeddingError, match="unexpected"):
        OllamaEmbedder(client=client_returning(handler)).embed(["a"])


def test_wrong_number_of_vectors_becomes_embedding_error():
    with pytest.raises(EmbeddingError, match="unexpected"):
        OllamaEmbedder(client=client_returning(vectors([1.0]))).embed(["a", "b"])

# ---- task prefixes ------------------------------------------------------------
def sent_inputs(model, call):
    seen = []

    def handler(request):
        seen.extend(json.loads(request.content)["input"])
        return httpx.Response(200, json={"embeddings": [[0.1]]})

    call(OllamaEmbedder(model=model, client=client_returning(handler)))
    return seen


def test_nomic_gets_different_prefixes_for_documents_and_questions():
    model = "nomic-embed-text"
    assert sent_inputs(model, lambda e: e.embed_documents(["a"])) == ["search_document: a"]
    assert sent_inputs(model, lambda e: e.embed_query("a")) == ["search_query: a"]


def test_other_models_get_no_prefix():
    assert sent_inputs("all-minilm", lambda e: e.embed_documents(["a"])) == ["a"]
    assert sent_inputs("all-minilm", lambda e: e.embed_query("a")) == ["a"]
