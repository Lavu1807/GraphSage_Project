import os

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

from ingestion.metadata import MetadataManager
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    def __init__(self):
        """Initializes the DocumentLoader with supported loaders."""
        self.metadata_manager = MetadataManager()
        self.supported_extensions = {
            ".pdf": PyPDFLoader,
            ".docx": Docx2txtLoader,
            ".txt": TextLoader,
            ".md": UnstructuredMarkdownLoader,
        }

    def load_document(self, file_path: str) -> list[Document]:
        """
        Detects file type, selects the correct loader, and returns LangChain Documents.

        Args:
            file_path (str): The absolute or relative path to the file.

        Returns:
            List[Document]: A list of LangChain document objects.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the format is unsupported or file is empty.
            Exception: If there's a parsing failure.
        """
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")

        _, ext = os.path.splitext(file_path)
        ext = ext.lower()

        if ext not in self.supported_extensions:
            logger.error(f"Unsupported format: {ext}")
            raise ValueError(f"Unsupported format: {ext}")

        loader_class = self.supported_extensions[ext]
        try:
            logger.info(f"Loading document {file_path} using {loader_class.__name__}")
            loader = loader_class(file_path)
            documents = loader.load()

            if not documents:
                logger.warning(f"Document is empty: {file_path}")
                raise ValueError(f"Document is empty: {file_path}")

            # Generate and save master document metadata
            doc_metadata = self.metadata_manager.generate_document_metadata(file_path, ext)
            doc_metadata["total_pages"] = len(documents)
            self.metadata_manager.save_metadata(doc_metadata)

            for doc in documents:
                # Add necessary metadata for chunking stage
                doc.metadata["document_id"] = doc_metadata["document_id"]
                doc.metadata["filename"] = doc_metadata["filename"]
                doc.metadata["source"] = file_path
                doc.metadata["file_extension"] = ext
                doc.metadata["upload_timestamp"] = doc_metadata["upload_timestamp"]
                doc.metadata["sha256_hash"] = doc_metadata["sha256_hash"]
                # Note: page number is automatically extracted by loaders if available.

            logger.info(
                f"Successfully loaded {len(documents)} pages/chunks from {file_path} with ID {doc_metadata['document_id']}"
            )
            return documents

        except ValueError as ve:
            raise ve
        except Exception as e:
            logger.error(f"Parsing failure for {file_path}: {e}")
            raise Exception(f"Failed to parse document: {e}")

    def load_directory(self, dir_path: str) -> list[Document]:
        """
        Loads all supported documents from a directory.

        Args:
            dir_path (str): The directory containing files to load.

        Returns:
            List[Document]: List of all parsed document objects.
        """
        all_documents = []
        for root, _, files in os.walk(dir_path):
            for file in files:
                file_path = os.path.join(root, file)
                _, ext = os.path.splitext(file_path)
                if ext.lower() in self.supported_extensions:
                    try:
                        all_documents.extend(self.load_document(file_path))
                    except Exception as e:
                        logger.warning(f"Skipping {file_path} due to error: {e}")
        return all_documents
