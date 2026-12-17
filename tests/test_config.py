"""Tests for the Granite Docling and Qdrant configuration."""

from pathlib import Path

import pytest

from docling_japanese_books.config import (
    ChunkingConfig,
    Config,
    DatabaseConfig,
    DoclingConfig,
    OutputConfig,
    ProcessingConfig,
    SvgConfig,
    config,
)


def test_docling_config_defaults() -> None:
    docling = DoclingConfig()

    assert docling.vlm_model == "ibm-granite/granite-docling-v2-2b"
    assert docling.vlm_preset == "granite_docling_v2_2b"
    assert docling.vlm_tasks == ["detailed"]
    assert docling.generate_page_images is True
    assert docling.images_scale == 2.0
    assert docling.artifacts_path == ".models"


def test_database_config_local_defaults() -> None:
    database = DatabaseConfig()

    assert database.database_type == "qdrant"
    assert database.deployment_mode == "local"
    assert database.local_path == ".database/qdrant"
    assert database.get_connection_uri() == database.local_path
    assert database.get_connection_params() == {"path": database.local_path}


def test_database_config_remote() -> None:
    database = DatabaseConfig(
        deployment_mode="remote",
        qdrant_url="https://cluster.example",
        qdrant_api_key="secret",
    )

    assert database.get_connection_uri() == "https://cluster.example"
    assert database.get_connection_params() == {
        "url": "https://cluster.example",
        "api_key": "secret",
    }


def test_database_config_remote_requires_url() -> None:
    with pytest.raises(ValueError, match="QDRANT_URL"):
        DatabaseConfig(deployment_mode="remote").get_connection_uri()


def test_database_config_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported Qdrant deployment mode"):
        DatabaseConfig(deployment_mode="docker").get_connection_uri()


def test_chunking_config_defaults() -> None:
    chunking = ChunkingConfig()

    assert chunking.embedding_model == "BAAI/bge-m3"
    assert chunking.use_late_chunking is True
    assert chunking.get_preferred_strategy(chunking.embedding_model) == "late"
    assert chunking.supports_late_chunking(chunking.embedding_model) is True


def test_output_config_defaults() -> None:
    output = OutputConfig()

    assert set(output.output_formats) == {"json", "markdown", "html", "jsonl"}
    assert output.output_base_dir == "./output"


def test_processing_config_defaults() -> None:
    processing = ProcessingConfig()

    assert processing.batch_size > 0
    assert processing.max_workers > 0
    assert processing.show_progress is True


def test_svg_config_defaults_are_opt_in() -> None:
    svg = SvgConfig()

    assert svg.enabled is False
    assert svg.model == "baidu/Unlimited-SVG"
    assert svg.model_revision == ""
    assert svg.trust_remote_code is False
    assert svg.timeout_seconds > 0
    assert 0 <= svg.temperature <= 2


def test_global_config_composition() -> None:
    assert isinstance(config.docling, DoclingConfig)
    assert isinstance(config.database, DatabaseConfig)
    assert isinstance(config.chunking, ChunkingConfig)
    assert isinstance(config.output, OutputConfig)
    assert isinstance(config.processing, ProcessingConfig)
    assert isinstance(config.svg, SvgConfig)
    assert Config().get_output_path("raw") == Path("output/raw")


def test_output_directories_are_created(tmp_path: Path) -> None:
    app_config = Config()
    app_config.output.output_base_dir = str(tmp_path / "output")

    app_config.ensure_output_dirs()

    base = Path(app_config.output.output_base_dir)
    assert (base / "raw").is_dir()
    assert (base / "processed").is_dir()
    assert (base / "chunks").is_dir()
    assert (base / "images").is_dir()


def test_supported_file_detection() -> None:
    assert config.is_supported_file(Path("document.pdf"))
    assert config.is_supported_file(Path("document.docx"))
    assert config.is_supported_file(Path("IMAGE.JPG"))
    assert not config.is_supported_file(Path("archive.zip"))


def test_database_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_DEPLOYMENT_MODE", "remote")
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")

    database = DatabaseConfig()

    assert database.deployment_mode == "remote"
    assert database.qdrant_url == "https://qdrant.example"
    assert database.qdrant_api_key == "test-key"
    assert database.get_connection_params()["api_key"] == "test-key"


def test_database_environment_does_not_require_module_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.setenv("QDRANT_DEPLOYMENT_MODE", "local")

    database = DatabaseConfig()

    assert database.get_connection_params() == {"path": ".database/qdrant"}
