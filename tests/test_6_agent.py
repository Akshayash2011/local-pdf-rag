"""Step 6: write rag/agent.py until these pass.   pytest tests/test_6_agent.py"""
import dataclasses

import pytest

from rag.agent import NOT_FOUND, Answer, RagAgent
from rag.chunker import Chunk
from rag.embeddings import FakeEmbedder
from rag.llm import FakeLLM, LLMError
from rag.store import VectorStore

CATS = Chunk("cats purr", (1,))
DOGS = Chunk("dogs bark", (2,))
FISH = Chunk("fish swim", (3,))

VECTORS = {
    "cats purr": [1.0, 0.0],
    "dogs bark": [0.0, 1.0],
    "fish swim": [0.7, 0.7],
    "about cats": [1.0, 0.1],      # scores: cats 0.99, fish 0.77, dogs 0.10
}


def make_agent(*llm_answers, k=3, min_score=0.5):
    store = VectorStore(FakeEmbedder(VECTORS))
    store.add([CATS, DOGS, FISH])
    llm = FakeLLM(*llm_answers)
    return RagAgent(llm, store, k=k, min_score=min_score), llm


def test_returns_the_model_answer_with_its_source_pages():
    agent, _ = make_agent("Cats purr.")
    answer = agent.ask("about cats")
    assert answer == Answer("Cats purr.", (1, 3), False)      # cats is page 1, fish is page 3


def test_pages_are_unique_and_sorted():
    store = VectorStore(FakeEmbedder(VECTORS))
    store.add([Chunk("fish swim", (3, 1)), Chunk("cats purr", (1, 2))])
    agent = RagAgent(FakeLLM("ok"), store, min_score=0.5)
    assert agent.ask("about cats").pages == (1, 2, 3)


def test_refuses_without_calling_the_model_when_nothing_is_relevant():
    agent, llm = make_agent("should never be used", min_score=0.999999)
    answer = agent.ask("about cats")
    assert answer == Answer(NOT_FOUND, (), True)
    assert llm.prompts == []


def test_empty_store_refuses_without_calling_the_model():
    llm = FakeLLM("never")
    agent = RagAgent(llm, VectorStore(FakeEmbedder({})))
    assert agent.ask("about cats").refused is True
    assert llm.prompts == []


def test_when_the_model_says_i_dont_know_it_counts_as_a_refusal_with_no_sources():
    agent, _ = make_agent("I don't know.")
    answer = agent.ask("about cats")
    assert answer == Answer("I don't know.", (), True)


def test_refusal_check_ignores_case():
    agent, _ = make_agent("i DON'T know, sorry")
    assert agent.ask("about cats").refused is True


def test_prompt_contains_the_question_and_the_retrieved_text():
    agent, llm = make_agent("ok")
    agent.ask("about cats")
    prompt = llm.prompts[0]
    assert "about cats" in prompt
    assert "cats purr" in prompt and "fish swim" in prompt
    assert "dogs bark" not in prompt                             # too weak to be included


def test_prompt_labels_each_chunk_with_its_page():
    agent, llm = make_agent("ok")
    agent.ask("about cats")
    assert "[page 1]" in llm.prompts[0]
    assert "[page 3]" in llm.prompts[0]


def test_prompt_labels_a_multi_page_chunk_with_all_its_pages():
    store = VectorStore(FakeEmbedder(VECTORS))
    store.add([Chunk("cats purr", (1, 2))])
    llm = FakeLLM("ok")
    RagAgent(llm, store, min_score=0.5).ask("about cats")
    assert "[pages 1, 2]" in llm.prompts[0]


def test_prompt_tells_the_model_to_use_only_the_text_and_to_say_i_dont_know():
    agent, llm = make_agent("ok")
    agent.ask("about cats")
    assert "ONLY" in llm.prompts[0]
    assert "I don't know" in llm.prompts[0]


def test_k_limits_how_many_chunks_reach_the_prompt():
    agent, llm = make_agent("ok", k=1)
    answer = agent.ask("about cats")
    assert "cats purr" in llm.prompts[0] and "fish swim" not in llm.prompts[0]
    assert answer.pages == (1,)


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_blank_question_raises_value_error(question):
    agent, llm = make_agent("ok")
    with pytest.raises(ValueError):
        agent.ask(question)
    assert llm.prompts == []


def test_model_errors_are_not_hidden():
    agent, _ = make_agent(LLMError("model crashed"))
    with pytest.raises(LLMError, match="model crashed"):
        agent.ask("about cats")


def test_answer_is_immutable():
    agent, _ = make_agent("ok")
    with pytest.raises(dataclasses.FrozenInstanceError):
        agent.ask("about cats").text = "changed"