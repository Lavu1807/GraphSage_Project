import json
import time
from typing import Any

import ollama

from config import ADAPTIVE_RETRIEVAL_CONFIGS, DEFAULT_LLM_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)


class QueryClassifier:
    """
    Classifies user queries into specific intents to determine optimal
    retrieval and generation parameters dynamically.
    """

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL):
        self.model_name = model_name

    def classify(self, query: str) -> dict[str, Any]:
        """
        Classifies the query intent and returns suggested parameters.
        """
        start_time = time.time()
        prompt = f"""
        Analyze the following query and classify it into exactly one of the following categories:
        - Definition
        - Fact Lookup
        - Comparison
        - Reasoning
        - Summarization
        - Relationship Discovery
        - Multi-hop Reasoning

        Return a JSON object with:
        - query_type: The exact category name from the list above.
        - confidence: A float between 0.0 and 1.0 indicating your confidence.
        - reason: A short sentence explaining why this category was chosen.

        Query: "{query}"
        """

        default_result = {
            "query_type": "Default",
            "confidence": 1.0,
            "reason": "Fallback due to classification failure.",
            "recommended_top_k": ADAPTIVE_RETRIEVAL_CONFIGS["Default"]["top_k"],
            "recommended_graph_depth": ADAPTIVE_RETRIEVAL_CONFIGS["Default"]["graph_depth"],
        }

        try:
            response = ollama.chat(
                model=self.model_name, messages=[{"role": "user", "content": prompt}], format="json"
            )

            result = json.loads(response["message"]["content"])
            query_type = result.get("query_type", "Default")

            # Map parameters based on config
            configs = ADAPTIVE_RETRIEVAL_CONFIGS.get(
                query_type, ADAPTIVE_RETRIEVAL_CONFIGS["Default"]
            )
            result["recommended_top_k"] = configs["top_k"]
            result["recommended_graph_depth"] = configs["graph_depth"]

            latency = time.time() - start_time
            logger.info(
                f"Query classified as '{query_type}' (Confidence: {result.get('confidence', 0):.2f}) "
                f"in {latency:.2f}s. Params: top_k={configs['top_k']}, graph_depth={configs['graph_depth']}"
            )
            return result

        except Exception as e:
            logger.error(f"Query classification failed: {e}. Falling back to defaults.")
            return default_result
