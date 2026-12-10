"""Additional configuration edge-case tests."""

from pathlib import Path

import pytest

from docling_japanese_books.config import DatabaseConfig, config


@pytest.mark.parametrize(
    ("mode", "expected_error"),
    [
        ("remote", "QDRANT_URL"),
        ("docker", "Unsupported Qdrant deployment mode"),
    ],
)
def test_invalid_database_modes(mode: str, expected_error: str) -> None:
    database = DatabaseConfig(deployment_mode=mode)

    with pytest.raises(ValueError, match=expected_error):
        database.get_connection_params()


def test_remote_database_without_api_key_is_allowed() -> None:
    database = DatabaseConfig(
        deployment_mode="remote",
        qdrant_url="https://cluster.example",
    )

    assert database.get_connection_params() == {"url": "https://cluster.example"}


@pytest.mark.parametrize(
    "subdirectory",
    ["", "test with spaces", "test-data_123", "sub/directory", "sub//directory"],
)
def test_output_path_handles_subdirectories(subdirectory: str) -> None:
    assert isinstance(config.get_output_path(subdirectory), Path)


def test_configuration_ranges() -> None:
    assert 1 <= config.chunking.max_chunk_tokens <= 100_000
    assert 0 <= config.chunking.chunk_overlap <= config.chunking.max_chunk_tokens
    assert 0.1 <= config.docling.images_scale <= 10
    assert 1 <= config.docling.max_file_size_mb <= 10_000
    assert 1 <= config.docling.max_num_pages <= 1_000_000
    assert 1 <= config.processing.batch_size <= 10_000
    assert config.database.embedding_dimension > 0


def test_model_and_database_identifiers() -> None:
    assert config.docling.vlm_model == "ibm-granite/granite-docling-v2-2b"
    assert "/" in config.chunking.embedding_model
    assert config.database.collection_name.replace("_", "").isalnum()
    assert config.database.database_type == "qdrant"
    assert config.database.deployment_mode in {"local", "remote"}


def test_supported_output_formats() -> None:
    assert {"json", "markdown", "html", "jsonl"} <= set(config.output.output_formats)


def test_chunk_overlap_is_bounded() -> None:
    overlap_ratio = config.chunking.chunk_overlap / config.chunking.max_chunk_tokens
    assert overlap_ratio <= 0.5
