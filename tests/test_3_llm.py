"""Step 3: write rag/llm.py until these pass.   pytest tests/test_3_llm.py"""
import json

import httpx
import pytest

from rag.llm import LLM, FakeLLM, LLMError, OllamaLLM


# ---- the port ---------------------------------------------------------------
def test_llm_cannot_be_used_directly():
    with pytest.raises(TypeError):
        LLM()


def test_llm_error_is_a_runtime_error():
    assert issubclass(LLMError, RuntimeError)


# ---- FakeLLM ----------------------------------------------------------------
def test_fake_is_an_llm_and_returns_scripted_answers_in_order():
    llm = FakeLLM("first", "second")
    assert isinstance(llm, LLM)
    assert llm.complete("a") == "first"
    assert llm.complete("b") == "second"


def test_fake_records_every_prompt():
    llm = FakeLLM("x", "y")
    llm.complete("hello")
    llm.complete("world")
    assert llm.prompts == ["hello", "world"]


def test_fake_raises_when_it_runs_out_of_answers():
    llm = FakeLLM("only one")
    llm.complete("a")
    with pytest.raises(LLMError, match="no more"):
        llm.complete("b")


def test_fake_can_script_a_failure():
    with pytest.raises(LLMError, match="boom"):
        FakeLLM(LLMError("boom")).complete("a")


# ---- OllamaLLM (no real Ollama: we hand it a fake network) --------------------
def client_returning(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def ok(content="  hello  "):
    def handler(request):
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})
    return handler


def test_returns_the_answer_text_stripped():
    llm = OllamaLLM(client=client_returning(ok("  hello  ")))
    assert llm.complete("hi") == "hello"


def test_is_an_llm():
    assert isinstance(OllamaLLM(client=client_returning(ok())), LLM)


def test_sends_model_prompt_and_deterministic_settings():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "ok"}})

    OllamaLLM(model="qwen3:8b", client=client_returning(handler)).complete("what is 2+2?")
    body = seen["body"]
    assert seen["url"].endswith("/api/chat")
    assert body["model"] == "qwen3:8b"
    assert body["messages"] == [{"role": "user", "content": "what is 2+2?"}]
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["temperature"] == 0


def test_ollama_not_running_gives_a_helpful_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="ollama serve"):
        OllamaLLM(client=client_returning(handler)).complete("hi")


def test_timeout_becomes_llm_error():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMError, match="timed out"):
        OllamaLLM(client=client_returning(handler)).complete("hi")


def test_http_error_status_becomes_llm_error_with_the_status():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'qwen3:8b' not found"})

    with pytest.raises(LLMError, match="404"):
        OllamaLLM(client=client_returning(handler)).complete("hi")


def test_unexpected_reply_shape_becomes_llm_error():
    def handler(request):
        return httpx.Response(200, json={"something": "else"})

    with pytest.raises(LLMError, match="unexpected"):
        OllamaLLM(client=client_returning(handler)).complete("hi")