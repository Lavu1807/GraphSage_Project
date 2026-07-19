import hashlib
import json
import os
import time
from typing import Any

from config import METADATA_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


class MetadataManager:
    """
    Centralized Metadata Manager for generating, validating, storing,
    and retrieving metadata for uploaded documents and chunks.
    """

    def __init__(self, metadata_dir: str = METADATA_DIR):
        self.metadata_dir = metadata_dir
        os.makedirs(self.metadata_dir, exist_ok=True)

    def _get_next_document_id(self) -> str:
        """Determines the next available DOC000X ID."""
        max_id = 0
        for filename in os.listdir(self.metadata_dir):
            if filename.endswith(".json") and filename.startswith("DOC"):
                # Extract the numeric part e.g. DOC0001 -> 1
                try:
                    num = int(filename[3:7])
                    if num > max_id:
                        max_id = num
                except ValueError:
                    continue
        next_id = max_id + 1
        return f"DOC{next_id:04d}"

    def compute_sha256(self, file_path: str) -> str:
        """Computes the SHA-256 checksum for a file."""
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                # Read and update hash string value in blocks of 4K
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.error(f"Failed to compute SHA-256 for {file_path}: {e}")
            return ""

    def generate_document_metadata(self, file_path: str, ext: str) -> dict[str, Any]:
        """Generates initial metadata for a document."""
        doc_id = self._get_next_document_id()
        checksum = self.compute_sha256(file_path)
        file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        last_modified = os.path.getmtime(file_path) if os.path.exists(file_path) else time.time()

        metadata = {
            "document_id": doc_id,
            "filename": os.path.basename(file_path),
            "absolute_path": os.path.abspath(file_path),
            "file_extension": ext,
            "file_size": file_size,
            "sha256_hash": checksum,
            "upload_timestamp": time.time(),
            "last_modified_time": last_modified,
            "total_pages": 0,  # Will be updated by loader/chunker
            "total_chunks": 0,  # Will be updated by chunker
            "detected_language": "en",  # Defaulting to en for now
            "processing_status": "Ingested",
            "chunks": [],  # To hold chunk metadata
        }

        logger.info(
            f"Generated metadata for {metadata['filename']}: ID={doc_id}, Checksum={checksum[:8]}..."
        )
        return metadata

    def generate_chunk_metadata(
        self,
        document_id: str,
        chunk_index: int,
        page_number: int,
        source: str,
        chunk_size: int,
        char_start: int,
        char_end: int,
        chunk_hash: str = "",
    ) -> dict[str, Any]:
        """Generates metadata for a single chunk."""
        # chunk_index is 0-indexed internally, we might 1-index it for ID
        chunk_id = f"{document_id}_CH{chunk_index + 1:03d}"

        return {
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "document_id": document_id,
            "page_number": page_number,
            "source": source,
            "chunk_size": chunk_size,
            "character_start": char_start,
            "character_end": char_end,
            "chunk_hash": chunk_hash,
        }

    def save_metadata(self, metadata: dict[str, Any]) -> str:
        """Saves document metadata to a JSON file."""
        doc_id = metadata.get("document_id")
        if not doc_id:
            raise ValueError("Cannot save metadata without a document_id")

        file_path = os.path.join(self.metadata_dir, f"{doc_id}.json")
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=4)
            logger.info(f"Saved metadata to {file_path}")
            return file_path
        except Exception as e:
            logger.error(f"Failed to save metadata for {doc_id}: {e}")
            raise

    def load_metadata(self, document_id: str) -> dict[str, Any] | None:
        """Loads metadata for a specific document_id."""
        file_path = os.path.join(self.metadata_dir, f"{document_id}.json")
        if not os.path.exists(file_path):
            logger.warning(f"Metadata file not found for {document_id}")
            return None

        try:
            with open(file_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load metadata for {document_id}: {e}")
            return None

    def update_metadata(self, document_id: str, updates: dict[str, Any]) -> bool:
        """Updates specific fields in a document's metadata."""
        metadata = self.load_metadata(document_id)
        if not metadata:
            return False

        metadata.update(updates)
        self.save_metadata(metadata)
        return True

    def delete_metadata(self, document_id: str) -> bool:
        """Deletes a metadata file."""
        file_path = os.path.join(self.metadata_dir, f"{document_id}.json")
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.info(f"Deleted metadata file {file_path}")
                return True
            except Exception as e:
                logger.error(f"Failed to delete metadata {file_path}: {e}")
                return False
        return False

    def validate_metadata(self, metadata: dict[str, Any]) -> bool:
        """Validates that essential fields are present."""
        required_fields = [
            "document_id",
            "filename",
            "absolute_path",
            "file_extension",
            "file_size",
            "sha256_hash",
            "upload_timestamp",
            "processing_status",
        ]
        for field in required_fields:
            if field not in metadata:
                logger.warning(f"Metadata validation failed: missing field '{field}'")
                return False
        return True
