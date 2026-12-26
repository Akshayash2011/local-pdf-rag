"""Type questions about a PDF.   .venv/bin/python ask.py [file.pdf]   (needs Ollama)"""
import sys

from rag.agent import RagAgent
from rag.chunker import chunk_pages
from rag.embeddings import OllamaEmbedder
from rag.llm import OllamaLLM
from rag.pdf_reader import read_pdf
from rag.store import VectorStore

store = VectorStore(OllamaEmbedder())
store.add(chunk_pages(read_pdf(sys.argv[1] if len(sys.argv) > 1 else "sample/sample.pdf")))
agent = RagAgent(OllamaLLM(), store)

print("Ask a question, or press Enter on an empty line to quit.")
while question := input("\nQ: ").strip():
    answer = agent.ask(question)
    print("A:", answer.text)
    if not answer.refused:
        print("   pages:", ", ".join(map(str, answer.pages)))
