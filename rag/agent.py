"""The agent: question in -> search -> grounded prompt -> model -> answer with sources."""
from dataclasses import dataclass

from .llm import LLM
from .store import Hit, VectorStore

NOT_FOUND = "I don't know: nothing relevant found in the document."

PROMPT = """Use ONLY the text below to answer. If the answer is not in the text, say "I don't know".
Answer the question directly in one or two short sentences.

TEXT:
{context}

QUESTION: {question}"""


@dataclass(frozen=True)
class Answer:
    text: str
    pages: tuple[int, ...]       # pages the answer came from; empty if refused
    refused: bool


def _label(pages):
    # (1,) -> "[page 1]"      (1, 2) -> "[pages 1, 2]"
    if len(pages) == 1:
        return f"[page {pages[0]}]"
    return "[pages " + ", ".join(str(p) for p in pages) + "]"


def build_prompt(question, hits):
    # one "[page N] chunk text" block per hit, separated by a blank line
    context = "\n\n".join(f"{_label(hit.chunk.pages)} {hit.chunk.text}" for hit in hits)
    return PROMPT.format(context=context, question=question)


class RagAgent:
    def __init__(self, llm: LLM, store: VectorStore, k: int = 8, min_score: float = 0.45):
        self.llm = llm
        self.store = store
        self.k = k
        self.min_score = min_score

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        hits = self.store.search(question, k=self.k, min_score=self.min_score)
        if not hits:
            return Answer(NOT_FOUND, (), True)            # refuse, without calling the model

        text = self.llm.complete(build_prompt(question, hits))
        if text.lower().startswith("i don't know"):
            return Answer(text, (), True)                 # the model refused: keep its words, no sources

        pages = tuple(sorted({page for hit in hits for page in hit.chunk.pages}))
        return Answer(text, pages, False)