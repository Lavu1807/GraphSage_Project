import os
import time
from typing import Any

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import CHROMA_DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL, FAISS_INDEX_DIR, TOP_K
from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreManager:
    """
    Manages embedding generation and vector storage using ChromaDB and FAISS.
    """

    def __init__(self):
        """Initializes the VectorStoreManager and connects to the vector databases."""
        self.embedding_model = EMBEDDING_MODEL
        self.chroma_dir = CHROMA_DB_DIR
        self.faiss_dir = FAISS_INDEX_DIR
        self.collection_name = COLLECTION_NAME
        self.top_k = TOP_K

        self.embeddings = None
        self.chroma_store = None
        self.faiss_store = None

        self.initialize_vector_store()

    def create_embeddings(self) -> HuggingFaceEmbeddings:
        """
        Initializes the sentence-transformers embedding model.

        Returns:
            HuggingFaceEmbeddings: The embedding model instance.
        """
        logger.info(f"Initializing embedding model: {self.embedding_model}")
        start_time = time.time()
        embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)

        # Determine embedding dimensions by embedding a dummy string
        test_emb = embeddings.embed_query("test")
        logger.info(
            f"Embedding model loaded in {time.time() - start_time:.2f}s. Dimensions: {len(test_emb)}"
        )

        return embeddings

    def initialize_vector_store(self):
        """
        Initializes embeddings, ChromaDB, and FAISS index.
        """
        self.embeddings = self.create_embeddings()

        # Initialize ChromaDB
        self.chroma_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.chroma_dir,
        )
        logger.info(f"ChromaDB initialized at {self.chroma_dir}")

        # Initialize FAISS (load if exists, else it will be created on first add)
        faiss_index_file = os.path.join(self.faiss_dir, "index.faiss")
        if os.path.exists(faiss_index_file):
            try:
                self.faiss_store = FAISS.load_local(
                    self.faiss_dir, self.embeddings, allow_dangerous_deserialization=True
                )
                logger.info(f"FAISS index loaded from {self.faiss_dir}")
            except Exception as e:
                logger.error(f"Failed to load FAISS index: {e}")
                self.faiss_store = None
        else:
            self.faiss_store = None
            logger.info(
                "No existing FAISS index found. It will be created when documents are added."
            )

    def add_documents(self, documents: list[Document]):
        """
        Adds chunked documents to both ChromaDB and FAISS, avoiding duplicates.

        Args:
            documents (List[Document]): List of chunked LangChain Document objects.
        """
        if not documents:
            logger.warning("No documents provided to add.")
            return

        start_time = time.time()

        # Deduplication based on source file
        incoming_sources = set(
            doc.metadata.get("source") for doc in documents if doc.metadata.get("source")
        )

        # Check ChromaDB for existing sources
        existing_sources = set()
        try:
            result = self.chroma_store.get(include=["metadatas"])
            if result and result.get("metadatas"):
                for meta in result["metadatas"]:
                    if meta and "source" in meta:
                        existing_sources.add(meta["source"])
        except Exception as e:
            logger.warning(f"Failed to check existing sources in ChromaDB: {e}")

        # Filter out documents already indexed
        docs_to_add = [
            doc for doc in documents if doc.metadata.get("source") not in existing_sources
        ]

        skipped_count = len(documents) - len(docs_to_add)
        if skipped_count > 0:
            logger.info(f"Skipped {skipped_count} document chunks that were already indexed.")

        if not docs_to_add:
            logger.info("All provided documents are already in the vector store.")
            return

        # Add to ChromaDB
        logger.info(f"Adding {len(docs_to_add)} chunks to ChromaDB...")
        self.chroma_store.add_documents(docs_to_add)

        # Add to FAISS
        logger.info(f"Adding {len(docs_to_add)} chunks to FAISS...")
        if self.faiss_store is None:
            self.faiss_store = FAISS.from_documents(docs_to_add, self.embeddings)
        else:
            self.faiss_store.add_documents(docs_to_add)

        # Persist FAISS
        self.faiss_store.save_local(self.faiss_dir)

        indexing_time = time.time() - start_time
        logger.info(f"Successfully indexed {len(docs_to_add)} chunks in {indexing_time:.2f}s")

        stats = self.get_collection_statistics()
        logger.info(f"Current collection size: {stats.get('total_vectors')} vectors.")

    def delete_documents(self, source: str):
        """
        Deletes documents from the vector store by source name.

        Args:
            source (str): The source file path to remove.
        """
        try:
            # Fetch ids to delete from Chroma
            result = self.chroma_store.get(where={"source": source})
            ids_to_delete = result.get("ids", [])

            if ids_to_delete:
                self.chroma_store.delete(ids=ids_to_delete)
                logger.info(
                    f"Deleted {len(ids_to_delete)} chunks for source: {source} from ChromaDB."
                )
            else:
                logger.info(f"No chunks found for source: {source}")

            # FAISS targeted deletion requires index rebuilding, logging a warning for now
            logger.warning(
                "Targeted deletion in FAISS is complex; consider rebuilding the FAISS index if necessary."
            )

        except Exception as e:
            logger.error(f"Error deleting documents for source {source}: {e}")

    def delete_chunks(self, chunk_ids: list[str]):
        """
        Deletes specific chunks from the vector store by their chunk_ids.

        Args:
            chunk_ids (List[str]): List of chunk_ids to delete.
        """
        if not chunk_ids:
            return

        try:
            # Query chroma to get the internal DB IDs for these chunk_ids
            result = self.chroma_store.get(where={"chunk_id": {"$in": chunk_ids}})
            ids_to_delete = result.get("ids", [])

            if ids_to_delete:
                self.chroma_store.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} specific chunks from ChromaDB.")
            else:
                logger.info("No matching specific chunks found in ChromaDB to delete.")

            # FAISS fallback warning
            logger.warning(
                "Targeted chunk deletion in FAISS requires rebuild. Chunks remain in FAISS."
            )

        except Exception as e:
            logger.error(f"Error deleting specific chunks: {e}")

    def update_documents(self, source: str, new_documents: list[Document]):
        """
        Updates documents for a specific source by deleting old and adding new.

        Args:
            source (str): The source file path to update.
            new_documents (List[Document]): The new chunked documents.
        """
        logger.info(f"Updating documents for source: {source}")
        self.delete_documents(source)
        self.add_documents(new_documents)

    def similarity_search(
        self, query: str, top_k: int = None, use_faiss: bool = False
    ) -> list[Document]:
        """
        Performs similarity search on the vector store.

        Args:
            query (str): The query string.
            top_k (int, optional): Number of results to return. Defaults to config value.
            use_faiss (bool): If True, uses FAISS instead of ChromaDB. Defaults to False.

        Returns:
            List[Document]: The most similar document chunks.
        """
        k = top_k or self.top_k
        logger.info(
            f"Performing similarity search for query: '{query}' (k={k}, engine={'FAISS' if use_faiss else 'ChromaDB'})"
        )

        if use_faiss and self.faiss_store:
            return self.faiss_store.similarity_search(query, k=k)
        else:
            return self.chroma_store.similarity_search(query, k=k)

    def get_collection_statistics(self) -> dict[str, Any]:
        """
        Returns statistics about the vector store collection.

        Returns:
            Dict[str, Any]: A dictionary containing collection stats.
        """
        stats = {
            "total_vectors": 0,
            "collection_name": self.collection_name,
            "chroma_dir": self.chroma_dir,
            "faiss_dir": self.faiss_dir,
        }

        try:
            # For Chroma
            result = self.chroma_store.get(include=[])
            stats["total_vectors"] = len(result.get("ids", []))
        except Exception as e:
            logger.error(f"Failed to get collection statistics: {e}")

        return stats
