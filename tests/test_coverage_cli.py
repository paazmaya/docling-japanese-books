import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner
from rich.console import Console

from docling_japanese_books import cli
from docling_japanese_books.downloader import DownloadResult
from docling_japanese_books.processor import ProcessingResults


def test_display_helpers_and_config_modes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    console = Console(file=None)
    cli.setup_logging("DEBUG")
    cli.display_config_panel(console, tmp_path)
    original = cli.config.database.deployment_mode
    cli.config.database.deployment_mode = "remote"
    cli.display_config_panel(console, tmp_path, True)
    cli.config.database.deployment_mode = original
    cli.handle_dry_run([Path(f"{index}.pdf") for index in range(12)], console)
    cli.display_results(
        ProcessingResults(
            failure_count=1,
            total_time=2,
            errors=[f"e{i}" for i in range(6)],
            svg_success_count=1,
            svg_failure_count=2,
        ),
        [tmp_path / "x"],
        console,
    )


def test_process_command_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    directory = tmp_path / "docs"
    directory.mkdir()
    file_path = directory / "book.pdf"
    file_path.write_bytes(b"x")

    class FakeProcessor:
        def __init__(self, **_kwargs: Any) -> None:
            self.closed = False

        def discover_files(self, _directory: Path) -> list[Path]:
            return [file_path]

        def initialize_runtime(self) -> None:
            return None

        def process_files(self, _files: list[Path]) -> ProcessingResults:
            return ProcessingResults(success_count=1, total_time=1)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(cli, "DocumentProcessor", FakeProcessor)
    result = runner.invoke(cli.cli, ["process", str(directory), "--dry-run"])
    assert result.exit_code == 0
    result = runner.invoke(cli.cli, ["process", str(directory), "--svg", "--verbose"])
    assert result.exit_code == 0

    class NoFiles(FakeProcessor):
        def discover_files(self, _directory: Path) -> list[Path]:
            return []

    monkeypatch.setattr(cli, "DocumentProcessor", NoFiles)
    assert runner.invoke(cli.cli, ["process", str(directory)]).exit_code == 0

    class BrokenInit(FakeProcessor):
        def __init__(self, **_kwargs: Any) -> None:
            raise RuntimeError("init failed")

    monkeypatch.setattr(cli, "DocumentProcessor", BrokenInit)
    assert runner.invoke(cli.cli, ["process", str(directory)]).exit_code == 1

    class BrokenDiscover(FakeProcessor):
        def discover_files(self, _directory: Path) -> list[Path]:
            raise OSError("discover failed")

    monkeypatch.setattr(cli, "DocumentProcessor", BrokenDiscover)
    assert runner.invoke(cli.cli, ["process", str(directory)]).exit_code == 1

    class Interrupted(FakeProcessor):
        def process_files(self, _files: list[Path]) -> ProcessingResults:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "DocumentProcessor", Interrupted)
    assert runner.invoke(cli.cli, ["process", str(directory)]).exit_code == 1


def test_download_helpers_and_command(monkeypatch: pytest.MonkeyPatch):
    console = Console(file=None)
    downloader = SimpleNamespace(
        check_models_exist=lambda: {"conversion": True, "embedding": False}
    )
    assert not cli._check_existing_models(console, downloader)
    downloader.check_models_exist = lambda: {"conversion": True, "embedding": True}
    assert cli._check_existing_models(console, downloader)
    results = {
        "ok": DownloadResult(True, Path("model")),
        "bad": DownloadResult(False, error="offline"),
    }
    cli._display_download_results(console, results)

    class FakeDownloader:
        def check_models_exist(self) -> dict[str, bool]:
            return {"conversion": True, "embedding": True}

        def download_all_models(self) -> dict[str, DownloadResult]:
            return results

        def get_model_info(self) -> dict[str, str]:
            return {"conversion": "conversion", "embedding": "embedding"}

    monkeypatch.setattr(cli, "ModelDownloader", FakeDownloader)
    runner = CliRunner()
    assert runner.invoke(cli.cli, ["download"]).exit_code == 0
    assert runner.invoke(cli.cli, ["download", "--force", "--verbose"]).exit_code == 0
    assert "Conversion" in cli._get_download_config_panel()

    class Interrupted(FakeDownloader):
        def download_all_models(self) -> dict[str, DownloadResult]:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "ModelDownloader", Interrupted)
    assert runner.invoke(cli.cli, ["download", "--force"]).exit_code == 1

    class Failed(FakeDownloader):
        def download_all_models(self) -> dict[str, DownloadResult]:
            raise RuntimeError("network")

    monkeypatch.setattr(cli, "ModelDownloader", Failed)
    assert runner.invoke(cli.cli, ["download", "--force"]).exit_code == 1


def test_search_evaluate_and_database_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from docling_japanese_books import vector_db

    runner = CliRunner()

    class DB:
        def __init__(self) -> None:
            self.closed = False

        def search_similar(self, _query: str, **_kwargs: Any) -> list[dict[str, Any]]:
            return [
                {
                    "document_id": "doc",
                    "similarity_score": 0.9,
                    "text": "answer" * 100,
                }
            ]

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(vector_db, "QdrantVectorDB", DB)
    assert runner.invoke(cli.cli, ["search", "needle"]).exit_code == 0
    monkeypatch.setattr(DB, "search_similar", lambda *_a, **_k: [])
    assert runner.invoke(cli.cli, ["search", "needle"]).exit_code == 0
    monkeypatch.setattr(DB, "search_similar", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("db")))
    assert runner.invoke(cli.cli, ["search", "needle"]).exit_code == 1

    from docling_japanese_books import embedding_evaluation

    monkeypatch.setattr(embedding_evaluation, "main", lambda: None)
    documents = tmp_path / "documents.json"
    documents.write_text(json.dumps({"doc": "text"}))
    output = tmp_path / "evaluation.json"
    assert runner.invoke(
        cli.cli,
        ["evaluate", "--documents", str(documents), "--output", str(output), "--verbose"],
    ).exit_code == 0
    assert runner.invoke(cli.cli, ["evaluate"]).exit_code == 0
    monkeypatch.setattr(
        embedding_evaluation,
        "main",
        lambda: (_ for _ in ()).throw(RuntimeError("evaluation")),
    )
    assert runner.invoke(cli.cli, ["evaluate"]).exit_code == 1

    original = cli.config.database.deployment_mode
    cli.config.database.deployment_mode = "remote"
    client = SimpleNamespace(get_collections=lambda: None, close=lambda: None)
    monkeypatch.setattr(cli, "QdrantClient", lambda **_kwargs: client)
    assert runner.invoke(cli.cli, ["config-db", "--mode", "remote", "--test-connection"]).exit_code == 0
    cli.config.database.deployment_mode = original
    monkeypatch.setattr(cli, "QdrantClient", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("remote qdrant")))
    assert runner.invoke(cli.cli, ["config-db", "--test-connection"]).exit_code == 1


def test_chunking_analysis_and_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runner = CliRunner()
    console = Console(file=None)
    assert cli._parse_model_list("a, b", False, console) == ["a", "b"]
    assert cli._parse_model_list(None, True, console)
    assert cli._parse_model_list(None, False, console) is None
    cli._parse_strategy_list("late, hybrid", console)
    cli._parse_strategy_list(None, console)
    cli._display_output_paths(tmp_path / "out.json", tmp_path / "report.md", console)

    analysis = {
        "models": {
            "model": {
                "supported_strategies": ["late"],
                "failed_strategies": ["x"],
                "best_strategy": {
                    "strategy": "late",
                    "metrics": {"context_preservation_score": 0.9},
                },
            }
        },
        "recommendations": {"production": ["one", "two", "three"]},
    }
    cli._display_analysis_summary(analysis, console)
    monkeypatch.setattr(cli, "_run_chunking_analysis", lambda *_a: analysis)
    monkeypatch.setattr(cli, "_save_analysis_results", lambda *_a: None)
    monkeypatch.setattr(cli, "_display_analysis_summary", lambda *_a: None)
    assert runner.invoke(
        cli.cli,
        ["chunking", "analyze", "--models", "model", "--strategies", "late"],
    ).exit_code == 0
    monkeypatch.setattr(
        cli,
        "_run_chunking_analysis",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("analysis")),
    )
    assert runner.invoke(cli.cli, ["chunking", "analyze", "--verbose"]).exit_code == 1

    from docling_japanese_books import embedding_evaluation

    evaluator = SimpleNamespace(
        model_configs={
            "model": {
                "notes": "notes",
                "task": "task",
                "optimal_chunk_size": 100,
                "supports_late_chunking": True,
                "supported_strategies": ["late"],
                "preferred_strategy": "late",
                "fallback_strategies": ["traditional"],
            }
        },
        strategy_definitions={
            "late": {
                "name": "Late",
                "description": "description",
                "best_for": ["context"],
            }
        },
    )
    monkeypatch.setattr(
        embedding_evaluation,
        "MultiStrategyEmbeddingEvaluator",
        lambda: evaluator,
    )
    assert runner.invoke(cli.cli, ["chunking", "capabilities", "--model", "model"]).exit_code == 0
    assert runner.invoke(cli.cli, ["chunking", "capabilities", "--model", "missing"]).exit_code == 0
    assert runner.invoke(cli.cli, ["chunking", "capabilities"]).exit_code == 0
