from graph.graph_manager import KnowledgeGraphManager
from llm.entity_extractor import Entity
from llm.relationship_extractor import VALID_RELATIONSHIP_TYPES, Relationship
from utils.logger import get_logger

logger = get_logger(__name__)


class KnowledgeGraphBuilder:
    """
    Constructs the Neo4j knowledge graph using structured entities and relationships
    extracted by the LLM. Includes validation mechanisms.
    """

    def __init__(self, graph_manager: KnowledgeGraphManager):
        self.graph_manager = graph_manager

    def build_graph_from_entities(self, entities: list[Entity], relationships: list[Relationship]):
        """
        Consumes structured Pydantic entities and relationships and inserts them into Neo4j.
        """
        logger.info(
            f"Building graph from {len(entities)} entities and {len(relationships)} relationships."
        )

        for entity in entities:
            self.graph_manager.add_entity(entity)

        for rel in relationships:
            self.graph_manager.add_relationship(rel)

        logger.info("Graph construction complete.")

    def validate_graph(self) -> dict[str, int]:
        """
        Validates the graph for isolated nodes, duplicate edges, invalid relationships,
        and missing entity references.
        """
        logger.info("Starting Graph Validation...")
        validation_results = {
            "isolated_nodes": 0,
            "duplicate_edges": 0,
            "invalid_relationships": 0,
            "missing_entity_references": 0,
        }

        try:
            with self.graph_manager.driver.session() as session:
                # Detect isolated nodes
                res = session.run("MATCH (n:Entity) WHERE NOT (n)--() RETURN count(n) as isolated")
                validation_results["isolated_nodes"] = res.single()["isolated"]

                # Detect duplicate edges (same source, target, and type)
                res = session.run("""
                    MATCH (a)-[r]->(b)
                    WITH a, b, type(r) as t, count(r) as edge_count
                    WHERE edge_count > 1
                    RETURN sum(edge_count - 1) as duplicates
                """)
                validation_results["duplicate_edges"] = res.single()["duplicates"] or 0

                # Detect invalid relationships (not in VALID list)
                valid_types = [f"'{t}'" for t in VALID_RELATIONSHIP_TYPES]
                res = session.run(f"""
                    MATCH ()-[r]->()
                    WHERE NOT type(r) IN [{', '.join(valid_types)}]
                    RETURN count(r) as invalid
                """)
                validation_results["invalid_relationships"] = res.single()["invalid"]

                # Detect missing entity references (This usually happens if relations are added without MERGE nodes)
                # But since our add_relationship uses MERGE for nodes, they are technically created.
                # A "missing reference" could mean a node with no properties except name.
                res = session.run("""
                    MATCH (n:Entity) 
                    WHERE n.type IS NULL OR n.type = 'Unknown'
                    RETURN count(n) as missing_refs
                """)
                validation_results["missing_entity_references"] = res.single()["missing_refs"]

            logger.info(f"Graph Validation Results: {validation_results}")

        except Exception as e:
            logger.error(f"Graph validation failed: {e}")

        return validation_results
