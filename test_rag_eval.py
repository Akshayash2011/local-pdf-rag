"""Code-based eval of the RAG on sample/sample.pdf. Needs Ollama running.

    .venv/bin/python -m pytest test_rag_eval.py -v
"""
import pytest

from rag.agent import RagAgent
from rag.chunker import chunk_pages
from rag.embeddings import OllamaEmbedder
from rag.llm import OllamaLLM
from rag.pdf_reader import read_pdf
from rag.store import VectorStore

# (question, words the answer must contain). Add a line to add a test.
test_cases = [
    ("How long is the warranty?", ["18 months"]),
    ("How long is the battery covered by the warranty?", ["6 months"]),
    ("What comes in the box?", ["cable", "charger"]),
    ("How long does a full charge last?", ["12 hours"]),
    ("What is the support email?", ["help@cloudpeak.example"]),
    ("How long was the first model sold?", ["1 year", "6 months"]),
]

unanswerable = [
    "What is the price of the speaker?",
    "What is the capital of France?",
]


@pytest.fixture(scope="module")
def agent():
    store = VectorStore(OllamaEmbedder())
    store.add(chunk_pages(read_pdf("sample/sample.pdf")))
    return RagAgent(OllamaLLM(), store)


def missing_words(text, words):
    return [word for word in words if word.lower() not in text.lower()]


@pytest.mark.parametrize("question,words", test_cases)
def test_retrieval(agent, question, words):
    hits = agent.store.search(question, k=agent.k, min_score=agent.min_score)
    chunks = " ".join(hit.chunk.text for hit in hits)
    assert not missing_words(chunks, words)


@pytest.mark.parametrize("question,words", test_cases)
def test_answer(agent, question, words):
    answer = agent.ask(question).text
    assert not missing_words(answer, words), answer


@pytest.mark.parametrize("question", unanswerable)
def test_refusal(agent, question):
    answer = agent.ask(question)
    assert answer.refused, answer.text
