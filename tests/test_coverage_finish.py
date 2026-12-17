import argparse
import io
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from rich.console import Console

from docling_japanese_books import (
    cli,
    downloader,
    embedding_evaluation as evaluation,
    enhanced_chunking,
    image_processor,
    late_chunking,
    processor,
    query,
    svg_converter,
    vector_db,
)


def test_cli_analysis_real_file_helpers_and_failure_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = ModuleType("evaluate_all_chunking_strategies")

    class Analyzer:
        def analyze_model_capabilities(self, models: list[str] | None):
            return {"models": models}

        def generate_report(self, analysis: dict[str, Any], path: str):
            Path(path).write_text(str(analysis))

    module.ChunkingStrategyAnalyzer = Analyzer
    monkeypatch.setitem(sys.modules, "evaluate_all_chunking_strategies", module)
    console = Console(file=io.StringIO())
    result = cli._run_chunking_analysis(["model"], console)
    assert result == {"models": ["model"]}
    output = tmp_path / "analysis.json"
    report = tmp_path / "report.md"
    cli._save_analysis_results({"models": {}}, output, report, console)
    assert output.exists() and report.exists()

    class BrokenProcessor:
        def __init__(self, **_kwargs: Any):
            pass

        def discover_files(self, _directory: Path):
            return [_directory / "doc.pdf"]

        def initialize_runtime(self):
            return None

        def process_files(self, _files: list[Path]):
            raise RuntimeError("processing")

        def close(self):
            return None

    monkeypatch.setattr(cli, "DocumentProcessor", BrokenProcessor)
    result = CliRunner().invoke(cli.cli, ["process", str(tmp_path)])
    assert result.exit_code == 1

    original = cli.config.database.deployment_mode
    cli.config.database.deployment_mode = "local"
    monkeypatch.setattr(
        cli,
        "_test_database_connection",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("not qdrant")),
    )
    assert CliRunner().invoke(cli.cli, ["config-db", "--test-connection"]).exit_code == 1
    cli.config.database.deployment_mode = original
    downloader_instance = SimpleNamespace(
        check_models_exist=lambda: {"conversion": False, "embedding": False}
    )
    assert cli._check_existing_models(console, downloader_instance) is False
    cli._display_download_results(
        console,
        {"ok": downloader.DownloadResult(True), "bad": downloader.DownloadResult(False)},
    )


def test_downloader_and_vector_remaining_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    instance = object.__new__(downloader.ModelDownloader)
    instance.config = downloader.config.model_copy(deep=True)
    instance.logger = SimpleNamespace(info=lambda *_a: None, error=lambda *_a: None)
    instance.models_dir = tmp_path
    instance._download_model = lambda **_kwargs: downloader.DownloadResult(True, tmp_path)
    progress = SimpleNamespace()
    assert instance.download_conversion_model(progress, 1).success
    assert instance.download_embedding_model(progress, 1).success
    instance.total_models = 2
    instance.downloaded_count = 0
    instance.console = downloader.Console()
    instance.download_conversion_model = lambda *_a: downloader.DownloadResult(True)
    instance.download_embedding_model = lambda *_a: downloader.DownloadResult(True)
    instance.download_all_models()

    db = object.__new__(vector_db.QdrantVectorDB)
    db.config = processor.config.model_copy(deep=True)
    db.config.chunking.embedding_model = "jinaai/jina-embeddings-v4"
    db.config.docling.artifacts_path = str(tmp_path)
    db.logger = SimpleNamespace(info=lambda *_a: None)
    model = SimpleNamespace(get_embedding_dimension=lambda: db.config.database.embedding_dimension)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        vector_db,
        "SentenceTransformer",
        lambda name, **kwargs: seen.update(kwargs) or model,
    )
    monkeypatch.setattr(vector_db, "LateChunkingProcessor", lambda **_kwargs: object())
    db._setup_embedding_model()
    assert seen["model_kwargs"] == {"default_task": "retrieval"}
    db.client = SimpleNamespace(
        collection_exists=lambda _name: True,
        delete=lambda **_kwargs: None,
        upsert=lambda **_kwargs: None,
    )
    db.client.get_collection = lambda _name: SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=vector_db.VectorParams(
                    size=db.config.database.embedding_dimension,
                    distance=vector_db.Distance.COSINE,
                )
            )
        )
    )
    db._ensure_collection()
    db.late_chunking = None
    with pytest.raises(RuntimeError):
        db.insert_document_with_late_chunking("doc", "text")
    db.late_chunking = SimpleNamespace(process_document=lambda *_a: ([""], [np.array([1])]))
    assert db.insert_document_with_late_chunking("doc", "text") is True
    bare = object.__new__(vector_db.QdrantVectorDB)
    bare.close()


def test_evaluation_remaining_lines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    evaluator = evaluation.MultiStrategyEmbeddingEvaluator()
    attempts = 0

    def strategy(_model: str, _strategy: str, _task: Any):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError("bad")
        return SimpleNamespace()

    monkeypatch.setattr(evaluation, "create_chunking_strategy", strategy)
    _, fallback, _ = evaluator.create_chunking_strategy(evaluation.BGE_M3_MODEL, "late")
    assert fallback
    evaluator = evaluation.MultiStrategyEmbeddingEvaluator()

    class BadName:
        def lower(self):
            raise RuntimeError("bad")

    assert evaluator._evaluate_japanese_specificity([1], BadName()) == 0

    monkeypatch.setattr(evaluator, "evaluate_model_strategy", lambda *_a, **_k: evaluation.MultiStrategyEvaluationMetrics("m", "s", "c"))
    evaluator.evaluate_all_strategies("doc")
    assert evaluator.evaluate_all_strategies("doc", ["m"], ["s"]).model_results

    legacy = evaluation.EmbeddingEvaluator()
    legacy.late_chunking = None
    legacy.snowflake_arctic_model = None
    legacy.jina_v4_model = None
    legacy.traditional_model = None
    assert legacy._get_bge_m3_query_embedding("q") is None
    assert legacy._get_snowflake_query_embedding("q") is None
    assert legacy._get_jina_v4_query_embedding("q") is None
    assert legacy._get_traditional_query_embedding("q") is None
    legacy.load_models = lambda: None
    legacy._get_query_embedding = lambda *_a: None
    assert legacy.evaluate_japanese_specificity(["x"], [[1]]) == 0

    class BadModel:
        calls = 0

        def encode(self, *_a, **_k):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("encode")
            return np.array([1.0])

    legacy.jina_v4_model = BadModel()
    assert legacy._evaluate_jina_v4_late_chunking_approach("x")["embeddings"]
    legacy.jina_v4_model = None
    assert legacy._evaluate_jina_v4_late_chunking_approach("x")["embeddings"] == []
    legacy.calculate_cosine_similarity = lambda *_a: 1
    legacy.evaluate_context_preservation = lambda *_a: 1
    legacy.evaluate_japanese_specificity = lambda *_a, **_k: 1
    metrics = legacy._calculate_metrics(
        "m", "late_chunking", "doc", ["a", "b"], [np.array([1]), np.array([1])], 1
    )
    assert metrics.avg_cosine_similarity == 1
    serializable = legacy._convert_to_serializable(SimpleNamespace(value=1))
    assert serializable == {"value": 1}

    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluation", "--output", str(tmp_path / "x.json"), "--documents", "docs.json"],
    )
    args = evaluation._parse_arguments()
    assert args.documents == Path("docs.json")
    monkeypatch.setattr(evaluation, "_process_single_pdf", lambda _pdf, _logger: "content")
    assert evaluation._process_pdf_files_with_vision([Path("book.pdf")], SimpleNamespace()) == {
        "book": "content"
    }

    sample = SimpleNamespace(
        document_id="doc",
        bge_m3_improvement=2,
        snowflake_improvement=3,
        jina_v4_improvement=-1,
        traditional_metrics=SimpleNamespace(japanese_specific_score=0.1),
        late_chunking_metrics=SimpleNamespace(japanese_specific_score=0.2),
        snowflake_arctic_metrics=SimpleNamespace(japanese_specific_score=0.3),
        jina_v4_metrics=SimpleNamespace(japanese_specific_score=0.4),
        best_model="Snowflake",
    )
    legacy.print_summary([sample])
    sample.bge_m3_improvement = -2
    sample.snowflake_improvement = -2
    sample.jina_v4_improvement = -2
    legacy.print_summary([sample])


def test_processor_remaining_setup_and_save_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    instance = object.__new__(processor.DocumentProcessor)
    instance.logger = SimpleNamespace(
        info=lambda *_a, **_k: None,
        error=lambda *_a, **_k: None,
        warning=lambda *_a, **_k: None,
        debug=lambda *_a, **_k: None,
    )
    instance.config = processor.config.model_copy(deep=True)
    instance._svg_enabled = False
    instance._setup_chunker()
    assert instance.chunker

    from docling_japanese_books import vector_db as vector_module

    monkeypatch.setattr(vector_module, "QdrantVectorDB", lambda: object())
    instance._setup_vector_db()
    monkeypatch.setattr(
        vector_module, "QdrantVectorDB", lambda: (_ for _ in ()).throw(ImportError("db"))
    )
    with pytest.raises(RuntimeError, match="not installed"):
        instance._setup_vector_db()
    monkeypatch.setattr(
        vector_module, "QdrantVectorDB", lambda: (_ for _ in ()).throw(ValueError("db"))
    )
    with pytest.raises(RuntimeError, match="Failed to initialize"):
        instance._setup_vector_db()
    monkeypatch.setattr(processor, "ImageProcessor", lambda *_a: object())
    instance._setup_image_processor()

    client = SimpleNamespace(start=lambda: (_ for _ in ()).throw(RuntimeError("bad")), close=lambda: None)
    monkeypatch.setattr(processor, "SvgWorkerClient", lambda *_a: client)
    with pytest.raises(RuntimeError):
        instance._setup_svg_converter()

    monkeypatch.setattr(
        type(instance.config),
        "is_supported_file",
        lambda _self, _path: (_ for _ in ()).throw(OSError("scan")),
    )
    source = tmp_path / "book.pdf"
    source.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="scan directory"):
        instance.discover_files(tmp_path)

    source = tmp_path / "book.pdf"
    instance.config.chunking.use_late_chunking = True
    document = SimpleNamespace(export_to_markdown=lambda: "text")
    conv = SimpleNamespace(input=SimpleNamespace(file=source), document=document)
    instance._process_images = lambda *_a: []
    instance.chunker = SimpleNamespace(chunk=lambda _doc: [SimpleNamespace(text="chunk", refs=[])])
    instance.image_processor = SimpleNamespace(analyze_japanese_content=lambda _x: {})
    instance.vector_db = SimpleNamespace(
        insert_document_with_late_chunking=lambda **_k: True,
        insert_document=lambda **_k: True,
    )
    instance._save_output_formats = lambda *_a: None
    instance._save_document(conv)
    instance.config.chunking.use_late_chunking = False
    instance._save_document(conv)
    instance.vector_db.insert_document = lambda **_k: False
    instance._save_document(conv)


def test_image_chunking_svg_vector_query_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    image = image_processor.ImageProcessor()
    image.config = processor.config.model_copy(deep=True)
    image.config.output.output_base_dir = str(tmp_path)
    invalid = tmp_path / "invalid.png"
    invalid.write_bytes(b"invalid")
    picture = SimpleNamespace(
        image=SimpleNamespace(uri=f"file://{invalid}"),
        annotations=[],
        self_ref="ref",
    )
    assert image._process_picture(picture, "doc", 0, tmp_path, object()) is not None
    picture.annotations = SimpleNamespace(
        __iter__=lambda _self: (_ for _ in ()).throw(RuntimeError("annotations"))
    )
    assert image._extract_annotations(picture) == []
    monkeypatch.setattr(image, "_extract_image_data", lambda _picture: (_ for _ in ()).throw(RuntimeError("bad")))
    assert image._process_picture(picture, "doc", 0, tmp_path, object()) is None

    strategy = enhanced_chunking.UniversalLateChunking("model")
    strategy.model = SimpleNamespace(__getitem__=lambda _self, _i: object())
    strategy.load_model()
    assert not strategy._supports_token_level
    hybrid = enhanced_chunking.HybridChunkingStrategy("model", ["hierarchical"])
    hybrid.model = object()
    hybrid.hierarchical_chunking = lambda _doc: (["h"], [np.array([1])])
    assert hybrid.process_document("x")[0] == ["h"]

    late = late_chunking.LateChunkingProcessor("model")
    late._use_flag_model = False
    late.simple_sentence_chunker("一。二。", 1)
    late.model = SimpleNamespace(
        encode=lambda values, **_k: {"dense_vecs": np.ones((len(values), 2))}
    )
    late.tokenizer = lambda *_a, **_k: io.StringIO()
    late.process_document = lambda _document: (["x"], [np.array([1])])
    late.tokenizer = lambda *_a, **_k: SimpleNamespace(
        to=lambda _d: None
    )

    client = svg_converter.SvgWorkerClient(processor.config.svg)
    monkeypatch.setattr(client, "_resolve_path", lambda _p: tmp_path / "missing")
    with pytest.raises(RuntimeError, match="environment is missing"):
        client.start()
    python = tmp_path / "python"
    worker = tmp_path / "worker.py"
    python.write_text("x")
    worker.write_text("x")
    monkeypatch.setattr(client, "_resolve_path", lambda path: python if path.endswith("python") else worker)
    with pytest.raises(RuntimeError, match="not executable"):
        client.start()
    python.chmod(0o700)
    worker.unlink()
    with pytest.raises(RuntimeError, match="script is missing"):
        client.start()
    process = SimpleNamespace(
        stdout=None,
        stdin=None,
        poll=lambda: None,
        wait=lambda **_k: 0,
    )
    worker.write_text("x")
    monkeypatch.setattr(svg_converter.subprocess, "Popen", lambda *_a, **_k: process)
    monkeypatch.setattr(client, "close", lambda: None)
    with pytest.raises(RuntimeError, match="channels"):
        client.start()
    client._process = SimpleNamespace(poll=lambda: 0)
    assert not client.convert(tmp_path / "x", tmp_path / "y").success
    client._closed = True
    client.close()
    assert svg_converter.SvgWorkerClient._resolve_path(str(tmp_path / "x")) == (
        tmp_path / "x"
    ).resolve()

    monkeypatch.setattr(query, "QdrantVectorDB", lambda: (_ for _ in ()).throw(RuntimeError("bad")))
    assert CliRunner().invoke(query.stats).exit_code == 0
