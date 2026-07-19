import time
from typing import Any

from langchain_core.documents import Document

from graph.graph_manager import KnowledgeGraphManager
from ingestion.metadata import MetadataManager
from retrieval.vector_store import VectorStoreManager
from utils.logger import get_logger

logger = get_logger(__name__)


class IndexManager:
    """
    Manages incremental indexing to avoid rebuilding the entire knowledge base.
    """

    def __init__(
        self,
        metadata_manager: MetadataManager,
        vector_store: VectorStoreManager,
        graph_manager: KnowledgeGraphManager,
    ):
        self.metadata_manager = metadata_manager
        self.vector_store = vector_store
        self.graph_manager = graph_manager

    def should_reindex(self, file_path: str, document_id: str) -> bool:
        """Checks if a document needs reindexing by comparing its SHA-256 hash."""
        needs_reindex = not self.compare_checksums(file_path, document_id)
        if not needs_reindex:
            logger.info(f"Document {document_id} has not changed. Skipping processing.")
        return needs_reindex

    def compare_checksums(self, file_path: str, document_id: str) -> bool:
        """
        Compares the current file's checksum with the stored metadata checksum.
        Returns True if they match (no change).
        """
        old_metadata = self.metadata_manager.load_metadata(document_id)
        if not old_metadata:
            return False

        new_hash = self.metadata_manager.compute_sha256(file_path)
        old_hash = old_metadata.get("sha256_hash")

        return new_hash == old_hash

    def detect_document_changes(
        self, old_metadata: dict[str, Any], new_chunks: list[Document]
    ) -> tuple[list[Document], list[str], list[Document]]:
        """
        Compares chunk hashes to find additions, deletions, and unchanged chunks.

        Returns:
            Tuple[chunks_to_add, chunk_ids_to_remove, chunks_unchanged]
        """
        old_chunks = old_metadata.get("chunks", [])
        old_hashes = {
            c.get("chunk_hash"): c.get("chunk_id") for c in old_chunks if c.get("chunk_hash")
        }

        new_hashes = {
            c.metadata.get("chunk_hash"): c for c in new_chunks if c.metadata.get("chunk_hash")
        }

        chunks_to_add = []
        chunks_unchanged = []

        # Find additions and unchanged
        for h, chunk in new_hashes.items():
            if h in old_hashes:
                # Retain the old chunk_id to keep IDs stable
                chunk.metadata["chunk_id"] = old_hashes[h]
                chunks_unchanged.append(chunk)
            else:
                chunks_to_add.append(chunk)

        # Find deletions (hashes in old but not in new)
        chunk_ids_to_remove = [
            chunk_id for h, chunk_id in old_hashes.items() if h not in new_hashes
        ]

        return chunks_to_add, chunk_ids_to_remove, chunks_unchanged

    def update_vector_store(self, chunks_to_add: list[Document], chunk_ids_to_remove: list[str]):
        """Updates the vector store incrementally."""
        if chunk_ids_to_remove:
            self.remove_deleted_chunks_from_vector(chunk_ids_to_remove)
        if chunks_to_add:
            self.vector_store.add_documents(chunks_to_add)

    def update_graph(self, chunk_ids_to_remove: list[str]):
        """
        Removes obsolete graph data. Additions are handled downstream by the extraction pipeline.
        """
        if chunk_ids_to_remove:
            self.graph_manager.delete_chunk_graph_data(chunk_ids_to_remove)

    def remove_deleted_chunks(self, chunk_ids_to_remove: list[str]):
        """Helper to remove chunks from ChromaDB, FAISS, and Neo4j."""
        self.update_graph(chunk_ids_to_remove)
        self.remove_deleted_chunks_from_vector(chunk_ids_to_remove)

    def remove_deleted_chunks_from_vector(self, chunk_ids_to_remove: list[str]):
        """Internal helper for vector deletion."""
        self.vector_store.delete_chunks(chunk_ids_to_remove)

    def synchronize_indexes(self, document_id: str, new_chunks: list[Document]) -> list[Document]:
        """
        Main orchestrator for incremental indexing. Detects changes, updates indexes,
        and keeps document IDs stable.

        Returns:
            List[Document]: The chunks that actually need further processing (e.g., LLM extraction).
        """
        start_time = time.time()
        old_metadata = self.metadata_manager.load_metadata(document_id)

        if not old_metadata:
            # First time ingestion
            logger.info(
                f"First-time ingestion for {document_id}. Indexing all {len(new_chunks)} chunks."
            )
            self.vector_store.add_documents(new_chunks)
            return new_chunks

        chunks_to_add, chunk_ids_to_remove, chunks_unchanged = self.detect_document_changes(
            old_metadata, new_chunks
        )

        logger.info(
            f"Incremental Indexing [Doc {document_id}]: "
            f"{len(chunks_unchanged)} chunks unchanged, {len(chunks_to_add)} added/updated, "
            f"{len(chunk_ids_to_remove)} removed."
        )

        if chunk_ids_to_remove or chunks_to_add:
            # Remove deleted/modified chunks from vector store and graph
            if chunk_ids_to_remove:
                self.remove_deleted_chunks(chunk_ids_to_remove)

            # Add new/modified chunks to vector store
            if chunks_to_add:
                self.vector_store.add_documents(chunks_to_add)

            # Note: The downstream ingestion pipeline is responsible for passing `chunks_to_add`
            # through the LLM Graph Extractor, so we don't do extraction here.

        time_saved = time.time() - start_time
        logger.info(f"Incremental indexing sync complete in {time_saved:.2f}s.")

        # Return only the new/modified chunks that need heavy LLM processing
        return chunks_to_add
