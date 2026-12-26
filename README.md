# RAG agent

Ask questions about a PDF. Runs locally with [Ollama](https://ollama.com).

```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python ask.py
```

Unit tests (no Ollama needed): `.venv/bin/python -m pytest`

Evaluation: `.venv/bin/python -m pytest test_rag_eval.py`
It runs on `sample/sample.pdf`, a manual for a made-up product.
