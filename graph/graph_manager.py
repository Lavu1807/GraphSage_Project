from typing import Any

from neo4j import GraphDatabase

from llm.relationship_extractor import VALID_RELATIONSHIP_TYPES, Relationship
from utils.helpers import Entity
from utils.logger import get_logger

logger = get_logger(__name__)


class KnowledgeGraphManager:
    """Manages the Neo4j knowledge graph for RAG."""

    def __init__(self, uri: str, user: str, password: str):
        """
        Initializes the connection to Neo4j database and creates indexes.

        Args:
            uri (str): Neo4j connection string.
            user (str): Database username.
            password (str): Database password.
        """
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        logger.info(f"Initialized KnowledgeGraphManager at {uri}")
        self.create_indexes()

    def close(self):
        """Close the database driver connection."""
        self.driver.close()
        logger.info("Closed Neo4j driver connection.")

    def clear_graph(self):
        """Clear all nodes and relationships from the database."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.info("Cleared all graph data.")

    def create_indexes(self):
        """Creates necessary indexes for query optimization."""
        with self.driver.session() as session:
            try:
                session.run(
                    "CREATE INDEX entity_name_index IF NOT EXISTS FOR (e:Entity) ON (e.name)"
                )
                session.run(
                    "CREATE INDEX entity_type_index IF NOT EXISTS FOR (e:Entity) ON (e.type)"
                )
                session.run(
                    "CREATE INDEX doc_id_index IF NOT EXISTS FOR (e:Entity) ON (e.source_doc)"
                )
                logger.info("Graph indexes verified/created.")
            except Exception as e:
                logger.warning(f"Failed to create indexes (they may already exist): {e}")

    def normalize_entity_name(self, name: str) -> str:
        """
        Normalizes an entity name to prevent duplicates.
        E.g., "Artificial Intelligence" -> "AI"

        Args:
            name (str): Original entity name.

        Returns:
            str: Normalized entity name.
        """
        if not name:
            return ""

        # Basic normalization: title case, strip extra spaces
        normalized = " ".join(name.strip().split()).title()

        # Simple alias dictionary (Can be expanded or replaced by LLM logic in ingestion)
        aliases = {"Ai": "AI", "A.I.": "AI", "Artificial Intelligence": "AI"}

        return aliases.get(normalized, normalized)

    def add_entity(self, entity: Entity):
        """
        Add an entity to the knowledge graph using optimized MERGE.

        Args:
            entity (Entity): The entity object to insert.
        """
        normalized_name = self.normalize_entity_name(entity.name)
        with self.driver.session() as session:
            session.run(
                """
                MERGE (e:Entity {name: $name})
                ON CREATE SET 
                    e.id = $id,
                    e.type = $entity_type,
                    e.description = $description,
                    e.source_doc = $source_doc,
                    e.source_chunk = $source_chunk
                ON MATCH SET
                    e.description = CASE WHEN e.description = 'Unknown' THEN $description ELSE e.description END
                """,
                id=entity.id,
                name=normalized_name,
                entity_type=entity.entity_type,
                description=entity.description,
                source_doc=entity.source_doc,
                source_chunk=entity.source_chunk,
            )

    def add_relationship(self, rel: Relationship):
        """
        Add a typed relationship between entities avoiding duplicates using MERGE.
        Updates confidence if the relationship already exists.

        Args:
            rel (Relationship): The structured relationship object to insert.
        """
        source_name = self.normalize_entity_name(rel.source_entity)
        target_name = self.normalize_entity_name(rel.target_entity)

        # Prevent self-loops
        if source_name == target_name:
            logger.warning(f"Prevented self-loop for entity: {source_name}")
            return

        # Validate relationship type
        rel_type = rel.relationship_type.strip().upper()
        if rel_type not in VALID_RELATIONSHIP_TYPES:
            rel_type = "RELATED_TO"

        # Safe injection of relationship type since we strictly validated it against an enum
        query = f"""
        MATCH (a:Entity {{name: $source}})
        MATCH (b:Entity {{name: $target}})
        MERGE (a)-[r:{rel_type}]->(b)
        ON CREATE SET 
            r.description = $description,
            r.confidence = $confidence,
            r.supporting_chunk_id = $supporting_chunk_id
        ON MATCH SET
            r.confidence = CASE WHEN $confidence > coalesce(r.confidence, 0.0) THEN $confidence ELSE r.confidence END,
            r.supporting_chunk_id = CASE WHEN $confidence > coalesce(r.confidence, 0.0) THEN $supporting_chunk_id ELSE r.supporting_chunk_id END
        """

        try:
            with self.driver.session() as session:
                session.run(
                    query,
                    source=source_name,
                    target=target_name,
                    description=rel.supporting_text,
                    confidence=rel.confidence,
                    supporting_chunk_id=rel.supporting_chunk_id,
                )
        except Exception as e:
            logger.error(
                f"Failed to add relationship {source_name} -[{rel_type}]-> {target_name}: {e}"
            )

    def delete_chunk_graph_data(self, chunk_ids: list[str]):
        """
        Safely removes relationships generated by the given chunk_ids.
        Also removes nodes that become isolated as a result.

        Args:
            chunk_ids (List[str]): List of chunk IDs to purge.
        """
        if not chunk_ids:
            return

        try:
            with self.driver.session() as session:
                # 1. Delete relationships solely supported by these chunks
                rel_res = session.run(
                    """
                    MATCH ()-[r]->() 
                    WHERE r.supporting_chunk_id IN $chunk_ids 
                    DELETE r
                    RETURN count(r) as deleted_rels
                """,
                    chunk_ids=chunk_ids,
                )
                deleted_rels = rel_res.single()["deleted_rels"]

                # 2. Delete nodes that were created by these chunks AND are now isolated
                node_res = session.run(
                    """
                    MATCH (n:Entity) 
                    WHERE n.source_chunk IN $chunk_ids AND NOT (n)--() 
                    DELETE n
                    RETURN count(n) as deleted_nodes
                """,
                    chunk_ids=chunk_ids,
                )
                deleted_nodes = node_res.single()["deleted_nodes"]

            logger.info(
                f"Targeted graph deletion: Removed {deleted_rels} relationships and {deleted_nodes} isolated nodes."
            )
        except Exception as e:
            logger.error(f"Error during targeted graph deletion: {e}")

    def find_related_entities(self, entity_name: str, hops: int = 2) -> list[dict]:
        """
        Find entities related within N hops, with full provenance and path traversal.

        Args:
            entity_name (str): The name of the starting entity.
            hops (int): Maximum depth to search. Default is 2.

        Returns:
            List[Dict]: A list of related entities and path descriptions.
        """
        normalized_name = self.normalize_entity_name(entity_name)
        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH path = (start:Entity)-[*1..{hops}]-(related:Entity)
                WHERE toLower(start.name) CONTAINS toLower($name) OR toLower(start.description) CONTAINS toLower($name)
                RETURN related.name as name,
                       related.description as description,
                       related.source_doc as source,
                       related.source_chunk as chunk,
                       [r in relationships(path) | {{source: startNode(r).name, target: endNode(r).name, type: type(r), description: r.description}}] as path_descriptions,
                       [n in nodes(path) | n.name] as node_path
                LIMIT 20
                """,
                name=normalized_name,
                hops=hops,
            )
            return [dict(record) for record in result]

    def get_graph_statistics(self) -> dict[str, Any]:
        """
        Calculates and returns comprehensive statistics about the knowledge graph.
        """
        stats = {
            "total_entities": 0,
            "total_relationships": 0,
            "average_degree": 0.0,
            "graph_density": 0.0,
            "relationship_distribution": {},
            "top_entities": [],
        }

        try:
            with self.driver.session() as session:
                entities_res = session.run("MATCH (n:Entity) RETURN count(n) as count").single()
                v = stats["total_entities"] = entities_res["count"] if entities_res else 0

                rels_res = session.run("MATCH ()-[r]->() RETURN count(r) as count").single()
                e = stats["total_relationships"] = rels_res["count"] if rels_res else 0

                # Graph Density: E / (V * (V - 1)) for directed graphs
                if v > 1:
                    stats["graph_density"] = round(e / (v * (v - 1)), 6)

                degree_res = session.run("""
                    MATCH (n:Entity)
                    OPTIONAL MATCH (n)-[r]-()
                    WITH n, count(r) AS degree
                    RETURN avg(degree) as avg_degree
                """).single()
                stats["average_degree"] = (
                    round(degree_res["avg_degree"] or 0.0, 2) if degree_res else 0.0
                )

                dist_res = session.run("""
                    MATCH ()-[r]->()
                    RETURN type(r) as rel_type, count(r) as count
                    ORDER BY count DESC
                """)
                stats["relationship_distribution"] = {r["rel_type"]: r["count"] for r in dist_res}

                top_res = session.run("""
                    MATCH (n:Entity)-[r]-()
                    RETURN n.name as name, count(r) as degree
                    ORDER BY degree DESC
                    LIMIT 5
                """)
                stats["top_entities"] = [
                    {"name": r["name"], "degree": r["degree"]} for r in top_res
                ]

        except Exception as e:
            logger.error(f"Failed to get graph statistics: {e}")

        return stats

    def semantic_search(self, query: str) -> list[dict]:
        """
        Search for relevant entities based on the query.

        Args:
            query (str): The query text to search for.

        Returns:
            List[Dict]: A list of matched entities.
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($query) 
                   OR toLower(e.description) CONTAINS toLower($query)
                RETURN e.name as name,
                       e.description as description,
                       e.source_doc as source,
                       e.source_chunk as chunk,
                       e.type as type
                LIMIT 10
                """,
                query=query,
            )
            return [dict(record) for record in result]
