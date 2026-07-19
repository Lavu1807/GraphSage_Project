import time
from typing import Any

from ollama import Client as OllamaClient

from config import DEFAULT_LLM_MODEL, OLLAMA_HOST
from utils.logger import get_logger

logger = get_logger(__name__)
ollama_client = OllamaClient(host=OLLAMA_HOST)


class QueryExpander:
    """
    Improves semantic recall by generating multiple semantically diverse
    search queries from a single user question before vector search.
    """

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL):
        self.model_name = model_name

    def generate_queries(self, original_query: str) -> list[str]:
        """
        Uses the LLM to generate 3 to 5 semantically diverse representations
        of the original query.
        """
        start_time = time.time()

        prompt = f"""
        You are an AI language model assistant. Your task is to generate 3 to 5 
        different versions of the given user question to retrieve relevant documents 
        from a vector database. By generating multiple perspectives on the user question, 
        your goal is to help the user overcome some of the limitations of distance-based 
        similarity search.
        
        Provide these alternative questions separated by newlines. Do not include 
        numbering, bullet points, or any other introductory text.
        
        Original question: {original_query}
        """

        try:
            response = ollama_client.chat(
                model=self.model_name, messages=[{"role": "user", "content": prompt}]
            )

            raw_output = response["message"]["content"]

            # Split by newline and clean up
            queries = [q.strip() for q in raw_output.split("\n") if q.strip()]

            # Strip potential bullet points or numbering that the LLM might have ignored instructions for
            cleaned_queries = []
            for q in queries:
                q = q.lstrip("1234567890.-* )")
                if q:
                    cleaned_queries.append(q)

            # Always include the original query
            final_queries = [original_query] + cleaned_queries[:4]

            latency = time.time() - start_time
            logger.info(f"Generated {len(final_queries)} expanded queries in {latency:.2f}s.")
            return final_queries

        except Exception as e:
            logger.error(f"Failed to generate expanded queries: {e}")
            return [original_query]

    def expand_query(self, query: str) -> list[str]:
        """Wrapper around generate_queries for semantic consistency."""
        return self.generate_queries(query)

    def merge_results(
        self, all_results: list[list[tuple[Any, float]]]
    ) -> tuple[list[tuple[Any, float]], int]:
        """
        Merges results from multiple queries, removing duplicates.
        Retains the highest score for a duplicate chunk.

        Args:
            all_results: A list where each element is the vector search result for one query.

        Returns:
            Tuple containing the merged unique results and the number of duplicates removed.
        """
        unique_chunks = {}
        duplicates_removed = 0

        for result_set in all_results:
            for chunk, score in result_set:
                # Use chunk_id if available, otherwise hash the content
                chunk_id = chunk.metadata.get("chunk_id")
                if not chunk_id:
                    chunk_id = hash(chunk.page_content)

                if chunk_id in unique_chunks:
                    duplicates_removed += 1
                    # Keep the higher score
                    if score > unique_chunks[chunk_id][1]:
                        unique_chunks[chunk_id] = (chunk, score)
                else:
                    unique_chunks[chunk_id] = (chunk, score)

        merged = list(unique_chunks.values())
        # Sort by score descending
        merged.sort(key=lambda x: x[1], reverse=True)

        return merged, duplicates_removed
