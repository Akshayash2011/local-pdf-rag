from abc import ABC, abstractmethod

import httpx


class LLMError(RuntimeError):
    """Anything that stops us getting an answer from the model."""


class LLM(ABC):
    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Send a prompt, return the model's answer text."""


class FakeLLM(LLM):
    """For tests: returns scripted answers in order and records the prompts it received."""

    def __init__(self, *answers):
        self._answers = list(answers)
        self.prompts = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self._answers:
            raise LLMError("FakeLLM has no more scripted answers")
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class OllamaLLM(LLM):
    """Talks to a model served by Ollama on this computer."""

    def __init__(self, model="qwen3:8b", base_url="http://localhost:11434",
                 timeout=120, client=None):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.client = client or httpx.Client()

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
        }
        try:
            reply = self.client.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            reply.raise_for_status()                       # 4xx/5xx -> HTTPStatusError
            return reply.json()["message"]["content"].strip()
        except httpx.ConnectError as e:
            raise LLMError("cannot reach Ollama: is it running? try `ollama serve`") from e
        except httpx.TimeoutException as e:
            raise LLMError(f"Ollama timed out after {self.timeout}s") from e
        except httpx.HTTPStatusError as e:
            raise LLMError(f"Ollama returned {e.response.status_code}: {e.response.text[:200]}") from e
        except (KeyError, ValueError, TypeError) as e:
            raise LLMError("unexpected reply from Ollama") from e