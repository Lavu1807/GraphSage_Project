from abc import ABC, abstractmethod
from typing import Any


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        pass

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        pass


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> Any:
        pass


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        pass


class GraphProvider(ABC):
    @abstractmethod
    def add_node(self, node_id: str, properties: dict[str, Any]):
        pass

    @abstractmethod
    def execute_query(self, query: str, parameters: dict[str, Any]) -> Any:
        pass


class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, **kwargs) -> dict[str, Any]:
        pass


class FeedbackProvider(ABC):
    @abstractmethod
    def submit_feedback(self, feedback_data: dict[str, Any]):
        pass
