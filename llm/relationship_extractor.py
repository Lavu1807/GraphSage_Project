import json
import time

from ollama import Client as OllamaClient
from pydantic import BaseModel

from config import DEFAULT_LLM_MODEL, OLLAMA_HOST
from utils.logger import get_logger

logger = get_logger(__name__)
ollama_client = OllamaClient(host=OLLAMA_HOST)


class Relationship(BaseModel):
    """Pydantic model for a structured typed relationship."""

    source_entity: str
    target_entity: str
    relationship_type: str
    confidence: float
    supporting_text: str
    supporting_chunk_id: str = ""


VALID_RELATIONSHIP_TYPES = [
    "USES",
    "IMPLEMENTS",
    "DEPENDS_ON",
    "CONNECTS_TO",
    "CALLS",
    "GENERATES",
    "STORES",
    "SUPPORTS",
    "BELONGS_TO",
    "PART_OF",
    "AUTHENTICATES",
    "PROVIDES",
    "REQUIRES",
    "REFERENCES",
    "RELATED_TO",
]


class RelationshipExtractor:
    """Extracts typed relationships from text using an LLM."""

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL):
        self.model_name = model_name

    def extract_relationships(self, text: str, source_chunk_id: str) -> list[Relationship]:
        """
        Uses the LLM to extract typed relationships from the given text chunk.
        """
        start_time = time.time()

        prompt = f"""
        Analyze the following text and extract relationships between key entities.
        
        You MUST use ONLY the following relationship types:
        {', '.join(VALID_RELATIONSHIP_TYPES)}
        If a relationship does not fit any specific type, use "RELATED_TO".
        
        For each relationship, provide:
        - source_entity: The name of the source entity.
        - target_entity: The name of the target entity.
        - relationship_type: One of the exact strings from the list above.
        - confidence: A float between 0.0 and 1.0 indicating your confidence.
        - supporting_text: A short quote or summary from the text justifying this relationship.
        
        TEXT:
        {text}
        
        Respond in JSON format exactly matching this structure:
        {{
          "relationships": [
            {{
              "source_entity": "...",
              "target_entity": "...",
              "relationship_type": "...",
              "confidence": 0.9,
              "supporting_text": "..."
            }}
          ]
        }}
        """

        try:
            response = ollama_client.chat(
                model=self.model_name, messages=[{"role": "user", "content": prompt}], format="json"
            )

            data = json.loads(response["message"]["content"])
            relationships = []

            raw_rels = data.get("relationships", [])
            for r in raw_rels:
                rel_type = r.get("relationship_type", "RELATED_TO").upper()
                if rel_type not in VALID_RELATIONSHIP_TYPES:
                    rel_type = "RELATED_TO"

                source = r.get("source_entity", "").strip()
                target = r.get("target_entity", "").strip()

                if not source or not target or source.lower() == target.lower():
                    continue  # Skip invalid or self-loops at extraction stage

                relationships.append(
                    Relationship(
                        source_entity=source,
                        target_entity=target,
                        relationship_type=rel_type,
                        confidence=float(r.get("confidence", 0.5)),
                        supporting_text=r.get("supporting_text", ""),
                        supporting_chunk_id=source_chunk_id,
                    )
                )

            latency = time.time() - start_time
            logger.info(
                f"Extracted {len(relationships)} typed relationships from chunk {source_chunk_id} "
                f"in {latency:.2f}s."
            )
            return relationships

        except Exception as e:
            logger.error(f"Failed to extract relationships from chunk {source_chunk_id}: {e}")
            return []
