import hashlib
import time
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE
from ingestion.metadata import MetadataManager
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentChunker:
    """
    A reusable document chunking pipeline utilizing LangChain's RecursiveCharacterTextSplitter.
    """

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        """
        Initializes the DocumentChunker with size and overlap parameters.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.metadata_manager = MetadataManager()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk_document(self, document: Document) -> list[Document]:
        """
        Chunks a single LangChain Document object into smaller chunks.

        Args:
            document (Document): The source LangChain Document.

        Returns:
            List[Document]: A list of chunked Document objects.
        """
        start_time = time.time()

        if not document.page_content or not document.page_content.strip():
            logger.warning("Attempted to chunk an empty document. Skipping.")
            return []

        # Split the document text
        raw_chunks = self.text_splitter.split_text(document.page_content)

        chunked_documents = []
        skipped = 0
        total_length = 0
        document_id = str(uuid.uuid4())

        for i, text_chunk in enumerate(raw_chunks):
            if not text_chunk.strip():
                skipped += 1
                continue

            # Create a new document with the chunked text and enhanced metadata
            new_metadata = document.metadata.copy()
            new_metadata.update(
                {
                    "chunk_id": str(uuid.uuid4()),
                    "chunk_index": i,
                    "total_chunks": len(raw_chunks),
                    "document_id": document_id,
                    "document_name": new_metadata.get("filename", "Unknown"),
                    "page_number": new_metadata.get("page", 1),  # page is often set by loaders
                    "source": new_metadata.get("source", "Unknown"),
                    "file_type": new_metadata.get("file_extension", "Unknown"),
                    "upload_timestamp": new_metadata.get("upload_timestamp", time.time()),
                }
            )

            chunked_documents.append(Document(page_content=text_chunk, metadata=new_metadata))
            total_length += len(text_chunk)

        processing_time = time.time() - start_time
        avg_size = total_length / len(chunked_documents) if chunked_documents else 0

        logger.info(
            f"Chunked 1 document into {len(chunked_documents)} chunks. "
            f"Skipped {skipped} empty chunks. Avg size: {avg_size:.1f} chars. "
            f"Time: {processing_time:.3f}s"
        )

        return chunked_documents

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Chunks a list of LangChain Document objects. Groups by document_id to update metadata correctly.
        """
        logger.info(f"Starting chunking for {len(documents)} document pages/sections.")
        start_time = time.time()

        all_chunks = []
        total_skipped = 0
        total_length = 0

        # Group incoming Langchain Documents by document_id
        from collections import defaultdict

        grouped_docs = defaultdict(list)
        for doc in documents:
            doc_id = doc.metadata.get("document_id", f"UNKNOWN_{uuid.uuid4().hex[:8]}")
            grouped_docs[doc_id].append(doc)

        for document_id, docs in grouped_docs.items():
            doc_chunks = []
            chunk_metadata_list = []

            for doc in docs:
                if not doc.page_content or not doc.page_content.strip():
                    total_skipped += 1
                    continue

                raw_chunks = self.text_splitter.split_documents([doc])

                for chunk in raw_chunks:
                    if not chunk.page_content.strip():
                        total_skipped += 1
                        continue

                    chunk_index = len(doc_chunks)
                    page_number = chunk.metadata.get("page", 1)
                    source = chunk.metadata.get("source", "Unknown")
                    chunk_size = len(chunk.page_content)
                    chunk_hash = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()

                    # Generate chunk metadata
                    chunk_meta = self.metadata_manager.generate_chunk_metadata(
                        document_id=document_id,
                        chunk_index=chunk_index,
                        page_number=page_number,
                        source=source,
                        chunk_size=chunk_size,
                        char_start=0,  # We'd need custom splitter for exact char offsets
                        char_end=chunk_size,
                        chunk_hash=chunk_hash,
                    )

                    new_metadata = chunk.metadata.copy()
                    new_metadata.update(chunk_meta)
                    # Also copy over fields needed for vector store if not present
                    new_metadata["document_name"] = new_metadata.get("filename", "Unknown")
                    new_metadata["file_type"] = new_metadata.get("file_extension", "Unknown")

                    chunk.metadata = new_metadata
                    doc_chunks.append(chunk)
                    chunk_metadata_list.append(chunk_meta)

            # Update the master metadata file for this document
            if not document_id.startswith("UNKNOWN"):
                self.metadata_manager.update_metadata(
                    document_id, {"total_chunks": len(doc_chunks), "chunks": chunk_metadata_list}
                )
                logger.info(
                    f"Updated master metadata for {document_id} with {len(doc_chunks)} chunks."
                )

            all_chunks.extend(doc_chunks)
            total_length += sum(len(c.page_content) for c in doc_chunks)

        processing_time = time.time() - start_time
        avg_size = total_length / len(all_chunks) if all_chunks else 0

        logger.info(
            f"Completed chunking {len(documents)} documents into {len(all_chunks)} chunks. "
            f"Skipped {total_skipped} empty chunks across docs. Avg size: {avg_size:.1f} chars. "
            f"Total time: {processing_time:.3f}s"
        )

        return all_chunks
