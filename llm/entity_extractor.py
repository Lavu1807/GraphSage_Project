import json
import time

from ollama import Client as OllamaClient
from pydantic import BaseModel, Field

from config import OLLAMA_HOST
from utils.logger import get_logger

logger = get_logger(__name__)
ollama_client = OllamaClient(host=OLLAMA_HOST)


class Entity(BaseModel):
    """Pydantic model for a structured entity."""

    name: str
    normalized_name: str
    entity_type: str
    confidence: float
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    source_doc: str = ""
    source_chunk: str = ""


class Relationship(BaseModel):
    """Pydantic model for a structured relationship."""

    source: str
    target: str
    relation_type: str
    description: str
    source_doc: str = ""


def normalize_entity_name(name: str) -> str:
    """Normalizes an entity name for deduplication and consistency."""
    if not name:
        return ""

    n_name = name.lower().strip()
    # Remove dots from acronyms (e.g. A.I. -> ai)
    n_name = n_name.replace(".", "")

    common_aliases = {
        "ai": "artificial intelligence",
        "ml": "machine learning",
        "jwt": "json web token",
        "nlp": "natural language processing",
        "llm": "large language model",
        "db": "database",
        "api": "application programming interface",
    }

    return common_aliases.get(n_name, n_name)


def extract_entities_with_llm(
    text: str, source_doc: str, model: str = "llama3.2"
) -> tuple[list[Entity], list[Relationship]]:
    """
    Use LLM to extract entities and relationships from text, ensuring structured output,
    normalization, and deduplication.
    """
    start_time = time.time()

    extraction_prompt = f"""Analyze the following text and extract:
1. KEY ENTITIES
2. RELATIONSHIPS between these entities

Supported entity types: Person, Organization, Framework, Programming Language, Library, Database, API, Tool, Concept, Technology, Other.

For each entity, provide:
- name: The entity name as found in text
- type: One of the supported entity types
- description: Brief description based on the text
- confidence: A float between 0.0 and 1.0 indicating confidence

For each relationship, provide:
- source: Source entity name
- target: Target entity name  
- type: Relationship type (e.g., WORKS_FOR, CREATED, USES, LOCATED_IN)
- description: Description of how they relate

TEXT:
{text}

Respond in JSON format exactly matching this structure:
{{
  "entities": [
    {{"name": "...", "type": "...", "description": "...", "confidence": 0.9}}
  ],
  "relationships": [
    {{"source": "...", "target": "...", "type": "...", "description": "..."}}
  ]
}}
"""

    try:
        response = ollama_client.chat(
            model=model, messages=[{"role": "user", "content": extraction_prompt}], format="json"
        )

        data = json.loads(response["message"]["content"])

        # Deduplication and Normalization Map
        entity_map: dict[str, Entity] = {}

        raw_entities = data.get("entities", [])
        for e in raw_entities:
            raw_name = e.get("name", "")
            if not raw_name:
                continue

            norm_name = normalize_entity_name(raw_name)

            if norm_name in entity_map:
                # Merge aliases
                existing = entity_map[norm_name]
                if raw_name not in existing.aliases and raw_name.lower() != existing.name.lower():
                    existing.aliases.append(raw_name)
                # Keep the higher confidence
                new_conf = e.get("confidence", 0.5)
                if new_conf > existing.confidence:
                    existing.confidence = new_conf
                    existing.description = e.get("description", existing.description)
            else:
                aliases = []
                if raw_name.lower() != norm_name.lower() and norm_name:
                    aliases.append(raw_name)

                entity_map[norm_name] = Entity(
                    name=raw_name,
                    normalized_name=norm_name,
                    entity_type=e.get("type", "Other"),
                    confidence=e.get("confidence", 0.8),
                    aliases=aliases,
                    description=e.get("description", ""),
                    source_doc=source_doc,
                    source_chunk=text[:200] + "...",
                )

        final_entities = list(entity_map.values())

        relationships = []
        for r in data.get("relationships", []):
            relationships.append(
                Relationship(
                    source=r.get("source", ""),
                    target=r.get("target", ""),
                    relation_type=r.get("type", "RELATED_TO"),
                    description=r.get("description", ""),
                    source_doc=source_doc,
                )
            )

        latency = time.time() - start_time
        duplicates_removed = len(raw_entities) - len(final_entities)

        logger.info(
            f"Extraction complete in {latency:.2f}s. "
            f"Extracted {len(final_entities)} unique entities (merged {duplicates_removed} duplicates) "
            f"and {len(relationships)} relationships from {source_doc}."
        )
        return final_entities, relationships

    except Exception as e:
        logger.error(f"Entity extraction error: {e}")
        return [], []
