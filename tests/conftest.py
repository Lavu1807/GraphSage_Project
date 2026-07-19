from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def mock_neo4j():
    """Globally mocks Neo4j GraphDatabase to prevent real connections."""
    with patch("neo4j.GraphDatabase.driver") as mock_driver:
        mock_driver.return_value = MagicMock()
        yield mock_driver


@pytest.fixture(autouse=True)
def mock_chroma():
    """Globally mocks ChromaDB Client to prevent real disk I/O."""
    with patch("chromadb.PersistentClient") as mock_client:
        mock_collection = MagicMock()
        mock_client.return_value.get_or_create_collection.return_value = mock_collection
        yield mock_collection


@pytest.fixture(autouse=True)
def mock_ollama():
    """Globally mocks Ollama chat to prevent real network calls."""
    with patch("ollama.chat") as mock_chat:
        mock_chat.return_value = {"message": {"content": "Mocked LLM Response"}}
        yield mock_chat


@pytest.fixture
def mock_metadata_manager():
    """Returns a mocked MetadataManager."""
    with patch("ingestion.metadata.MetadataManager") as MockMetadataManager:
        instance = MockMetadataManager.return_value
        instance.generate_document_id.return_value = "DOC0001"
        yield instance
