import time

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from config import RERANK_TOP_K, RERANKER_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker:
    """
    Reranks a list of retrieved Langchain Documents based on semantic relevance
    to the query using a HuggingFace Cross-Encoder model.
    """

    def __init__(self, model_name: str = RERANKER_MODEL, top_k: int = RERANK_TOP_K):
        self.model_name = model_name
        self.top_k = top_k
        logger.info(f"Loading CrossEncoder model: {self.model_name}")
        try:
            self.model = CrossEncoder(self.model_name)
        except Exception as e:
            logger.error(f"Failed to load CrossEncoder model {self.model_name}: {e}")
            raise e

    def score_document(self, query: str, doc_text: str) -> float:
        """Scores a single document against a query."""
        if not doc_text or not doc_text.strip():
            return -999.0
        return float(self.model.predict([query, doc_text])[0])

    def rerank_documents(
        self, query: str, documents: list[Document], top_k: int = None
    ) -> list[Document]:
        """
        Reranks a list of documents and assigns a rerank_score.
        """
        if not documents:
            return []

        k = top_k if top_k is not None else self.top_k
        start_time = time.time()

        # Prepare inputs: list of (query, text) tuples
        cross_inp = [[query, doc.page_content] for doc in documents]

        # Predict scores for all pairs at once (more efficient)
        try:
            scores = self.model.predict(cross_inp)
        except Exception as e:
            logger.error(f"Error during reranking predictions: {e}")
            return documents[:k]

        # Pair documents with their scores and preserve existing metadata
        docs_with_scores = []
        for i, doc in enumerate(documents):
            score = float(scores[i])
            # We preserve existing metadata, only add rerank_score
            new_metadata = doc.metadata.copy()
            new_metadata["rerank_score"] = score
            docs_with_scores.append(
                (Document(page_content=doc.page_content, metadata=new_metadata), score)
            )

        # Sort by score descending
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)

        # Take Top K
        reranked_docs = [doc for doc, score in docs_with_scores[:k]]

        latency = time.time() - start_time
        discarded = len(documents) - len(reranked_docs)
        avg_score = sum(scores) / len(scores) if len(scores) > 0 else 0.0

        logger.info(
            f"Reranking complete in {latency:.3f}s. "
            f"Reranked {len(documents)} chunks, kept {len(reranked_docs)}, discarded {discarded}. "
            f"Avg score: {avg_score:.2f}"
        )

        return reranked_docs

    def get_top_documents(
        self, query: str, documents: list[Document], top_k: int = None
    ) -> list[Document]:
        """Convenience method calling rerank_documents."""
        return self.rerank_documents(query, documents, top_k)
