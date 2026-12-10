"""Tests for persistent Qdrant storage without embedding model downloads."""

from pathlib import Path

import pytest

from docling_japanese_books.config import Config
from docling_japanese_books.vector_db import QdrantVectorDB


def _local_store(tmp_path: Path) -> QdrantVectorDB:
    store = QdrantVectorDB.__new__(QdrantVectorDB)
    store.logger = __import__("logging").getLogger(__name__)
    store.config = Config()
    store.config.database.local_path = str(tmp_path / "qdrant")
    store.config.database.embedding_dimension = 3
    store._setup_qdrant_client()
    store.generate_embedding = lambda text: [1.0, 0.5, len(text)]  # type: ignore[method-assign]
    return store


def test_local_qdrant_insert_search_delete(tmp_path: Path) -> None:
    store = _local_store(tmp_path)
    try:
        assert store.insert_document(
            "book-1",
            ["日本語の本文", "second chunk"],
            metadata={"file_path": "book.pdf"},
            chunk_metadata=[{"images": [{"hash": "abc"}]}, {"images": []}],
        )

        results = store.search_similar("日本語", limit=2)
        stats = store.get_collection_stats()

        assert len(results) == 2
        assert {result["document_id"] for result in results} == {"book-1"}
        assert results[0]["similarity_score"] >= 0
        assert stats["exists"] is True
        assert stats["vectors_count"] == 2

        assert store.delete_document("book-1")
        assert store.get_collection_stats()["vectors_count"] == 0
    finally:
        store.close()


def test_reprocessing_replaces_existing_document(tmp_path: Path) -> None:
    store = _local_store(tmp_path)
    try:
        store.insert_document("book-1", ["old"])
        store.insert_document("book-1", ["new-a", "new-b"])

        results = store.search_similar("new", limit=10)

        assert len(results) == 2
        assert {result["text"] for result in results} == {"new-a", "new-b"}
    finally:
        store.close()


def test_failed_reprocessing_keeps_existing_points(tmp_path: Path) -> None:
    store = _local_store(tmp_path)
    try:
        store.insert_document("book-1", ["old"])
        original_generate = store.generate_embedding

        def fail_embedding(text: str) -> list[float]:
            if text == "bad":
                raise RuntimeError("embedding failed")
            return original_generate(text)

        store.generate_embedding = fail_embedding  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="embedding failed"):
            store.insert_document("book-1", ["bad"])

        assert store.get_collection_stats()["vectors_count"] == 1
        assert store.search_similar("old", limit=1)[0]["text"] == "old"
    finally:
        store.close()
