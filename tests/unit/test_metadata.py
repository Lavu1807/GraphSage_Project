import pytest

from ingestion.metadata import MetadataManager


@pytest.fixture
def manager(tmp_path):
    # Overwrite the storage path to a temp dir for isolation
    return MetadataManager(storage_dir=str(tmp_path))


def test_generate_document_id(manager):
    doc_id1 = manager.generate_document_id()
    doc_id2 = manager.generate_document_id()
    assert doc_id1 == "DOC0001"
    assert doc_id2 == "DOC0002"


def test_generate_chunk_ids(manager):
    chunks = manager.generate_chunk_ids("DOC0005", 3)
    assert len(chunks) == 3
    assert chunks[0] == "DOC0005_CH001"
    assert chunks[2] == "DOC0005_CH003"


def test_compute_sha256(manager, tmp_path):
    file_path = tmp_path / "test.txt"
    file_path.write_text("Hello World")

    hash_val = manager.compute_sha256(str(file_path))
    assert isinstance(hash_val, str)
    assert len(hash_val) == 64
