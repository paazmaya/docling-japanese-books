import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from docling_japanese_books import embedding_evaluation as evaluation


class Strategy:
    def __init__(self, empty: bool = False) -> None:
        self.empty = empty

    def process_document(self, document: str, _length: int | None = None):
        if self.empty:
            return [], []
        return [document[:10], document[10:20]], [np.array([1.0, 1.0]), np.array([1.0, 0.5])]


def test_multi_strategy_evaluator_success_fallback_and_recommendations(
    monkeypatch: pytest.MonkeyPatch,
):
    evaluator = evaluation.MultiStrategyEmbeddingEvaluator()
    monkeypatch.setattr(
        evaluation,
        "create_chunking_strategy",
        lambda _model, strategy, _task: Strategy(strategy == "traditional"),
    )
    chunker, fallback, reason = evaluator.create_chunking_strategy(
        evaluation.BGE_M3_MODEL, "late"
    )
    assert isinstance(chunker, Strategy) and not fallback and reason is None
    metrics = evaluator.evaluate_model_strategy("document content", evaluation.BGE_M3_MODEL, "late", 10)
    assert metrics.num_chunks == 2 and metrics.context_preservation_score > 0
    assert evaluator._calculate_cosine_similarity([], [1]) == 0
    assert evaluator._calculate_cosine_similarity([1], [0]) == 0
    assert evaluator._calculate_cosine_similarity([1], [1]) == 1
    assert evaluator._evaluate_japanese_specificity([], "bge") == 0
    assert evaluator._evaluate_japanese_specificity([1], "BGE-M3") == 0.8
    assert evaluator._evaluate_japanese_specificity([1], "Jina") == 0.7
    assert evaluator._evaluate_japanese_specificity([1], "snowflake") == 0.6
    assert evaluator._evaluate_japanese_specificity([1], "other") == 0.4

    results = evaluator.evaluate_all_strategies(
        "document", [evaluation.BGE_M3_MODEL], ["late", "traditional"]
    )
    assert results.best_per_model
    assert evaluator._generate_recommendations(results)
    assert evaluator._generate_recommendations(evaluation.ComprehensiveEvaluationResults("none")) == [
        "⚠️ No successful evaluations found"
    ]


def test_multi_strategy_evaluator_failure_paths(monkeypatch: pytest.MonkeyPatch):
    evaluator = evaluation.MultiStrategyEmbeddingEvaluator()
    calls = 0

    def fail_requested(_model: str, strategy: str, _task: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("requested")
        return Strategy()

    monkeypatch.setattr(evaluation, "create_chunking_strategy", fail_requested)
    chunker, fallback, reason = evaluator.create_chunking_strategy(
        evaluation.ALL_MINILM_MODEL, "hybrid"
    )
    assert fallback and "traditional" in (reason or "")

    monkeypatch.setattr(
        evaluation,
        "create_chunking_strategy",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("all failed")),
    )
    with pytest.raises(RuntimeError, match="Cannot create"):
        evaluator.create_chunking_strategy("unknown", "late")
    metric = evaluator.evaluate_model_strategy("document", "unknown", "late")
    assert metric.chunking_method == "failed"


class EncodeModel:
    def __init__(self, task: bool = False) -> None:
        self.task = task

    def encode(self, value: str | list[str], **kwargs: Any):
        assert not self.task or kwargs.get("task") == evaluation.JINA_TASK_RETRIEVAL
        if kwargs.get("return_dense"):
            return {"dense_vecs": np.array([[1.0, 1.0]])}
        return np.array([1.0, 0.5])


def _legacy_evaluator(monkeypatch: pytest.MonkeyPatch) -> evaluation.EmbeddingEvaluator:
    monkeypatch.setattr(evaluation, "SentenceTransformer", lambda *_a, **_k: EncodeModel())
    evaluator = evaluation.EmbeddingEvaluator()
    evaluator.japanese_test_queries = evaluator.japanese_test_queries[:1]
    evaluator.load_models()
    assert evaluator.late_chunking is not None
    evaluator.late_chunking = SimpleNamespace(
        load_model=lambda: None,
        model=EncodeModel(),
        process_document=lambda _document: (
            ["late"],
            [np.array([1.0, 1.0])],
        ),
    )
    return evaluator


def test_legacy_evaluator_models_queries_and_approaches(monkeypatch: pytest.MonkeyPatch):
    evaluator = _legacy_evaluator(monkeypatch)
    evaluator.load_models()
    chunks = evaluator.simple_traditional_chunking("一二三四。五六七八。", max_length=7)
    assert len(chunks) == 2
    assert evaluator.calculate_cosine_similarity([0], [1]) == 0
    assert evaluator.evaluate_context_preservation("doc", ["one"], [[1, 1]]) == 1
    assert evaluator.evaluate_context_preservation("doc", [], []) == 1
    assert evaluator.evaluate_context_preservation("doc", ["a", "b"], [[1, 0], [0, 1]]) == 0
    assert evaluator._get_query_embedding("q", "bge_m3") is not None
    assert evaluator._get_query_embedding("q", "snowflake_arctic") is not None
    assert evaluator._get_query_embedding("q", "jina_v4") is not None
    assert evaluator._get_query_embedding("q", "unknown") is not None
    assert evaluator._get_model_type("late_chunking") == "bge_m3"
    assert evaluator._get_model_type("snowflake_arctic") == "snowflake_arctic"
    assert evaluator._get_model_type("jina_v4") == "jina_v4"
    assert evaluator._get_model_type("other") == "traditional"
    assert evaluator.evaluate_japanese_specificity(["chunk"], [[1, 1]]) >= 0

    for name in (
        "_evaluate_traditional_approach",
        "_evaluate_late_chunking_approach",
        "_evaluate_snowflake_arctic_approach",
        "_evaluate_jina_v4_approach",
        "_evaluate_jina_v4_late_chunking_approach",
    ):
        data = getattr(evaluator, name)("sentence。 sentence")
        assert "chunks" in data and "embeddings" in data

    evaluator.traditional_model = None
    evaluator.late_chunking = None
    evaluator.snowflake_arctic_model = None
    evaluator.jina_v4_model = None
    assert evaluator._evaluate_traditional_approach("x")["embeddings"] == []
    assert evaluator._evaluate_late_chunking_approach("x")["chunks"] == []
    assert evaluator._evaluate_snowflake_arctic_approach("x")["embeddings"] == []
    assert evaluator._evaluate_jina_v4_approach("x")["embeddings"] == []


def _result(doc_id: str = "doc") -> evaluation.EvaluationResults:
    metrics = evaluation.EvaluationMetrics(
        "model",
        "method",
        japanese_specific_score=0.5,
        avg_cosine_similarity=0.8,
        std_cosine_similarity=0.1,
        num_chunks=2,
        avg_chunk_length=20,
    )
    return evaluation.EvaluationResults(
        doc_id,
        metrics,
        metrics,
        metrics,
        metrics,
        10,
        2,
        20,
        "BGE-M3",
    )


def test_legacy_document_metrics_serialization_and_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    evaluator = _legacy_evaluator(monkeypatch)
    result = evaluator.evaluate_document("document", "doc")
    assert result.details["document_length"] == len("document")
    assert evaluator._calculate_improvement(
        evaluation.EvaluationMetrics("x", "x"), evaluation.EvaluationMetrics("y", "y")
    ) == 0
    assert evaluator._calculate_improvement(
        evaluation.EvaluationMetrics("x", "x", japanese_specific_score=1),
        evaluation.EvaluationMetrics("y", "y", japanese_specific_score=2),
    ) == 100
    assert evaluator._determine_best_model(
        evaluation.EvaluationMetrics("a", "a", japanese_specific_score=1),
        evaluation.EvaluationMetrics("b", "b", japanese_specific_score=4),
        evaluation.EvaluationMetrics("c", "c", japanese_specific_score=2),
        evaluation.EvaluationMetrics("d", "d", japanese_specific_score=3),
    ).startswith("BGE")

    output = tmp_path / "results.json"
    evaluator.save_results([result], output)
    assert output.exists()
    evaluator.print_summary([])
    evaluator.print_summary([_result()])

    for bge, short in ((10, "BGE-M3"), (-1, "Snowflake"), (-2, "Jina")):
        sample = _result(short)
        sample.bge_m3_improvement = bge
        sample.snowflake_improvement = 8
        sample.jina_v4_improvement = 6
        evaluator.print_summary([sample])

    assert evaluator._convert_to_serializable(np.float32(1.2)) == pytest.approx(1.2)
    assert evaluator._convert_to_serializable(np.int64(2)) == 2
    assert evaluator._convert_to_serializable(np.array([1])) == [1]
    assert evaluator._convert_to_serializable({"x": (1, 2)}) == {"x": [1, 2]}


def test_comparison_study_error_and_main_helpers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    evaluator = evaluation.EmbeddingEvaluator()
    monkeypatch.setattr(evaluator, "evaluate_document", lambda _doc, _id: (_ for _ in ()).throw(RuntimeError("bad")))
    monkeypatch.setattr(evaluator, "print_summary", lambda _results: None)
    assert evaluator.run_comparison_study({"bad": "doc"}) == []
    monkeypatch.setattr(evaluator, "evaluate_document", lambda doc, doc_id: _result(doc_id))
    saved: list[Path | None] = []
    monkeypatch.setattr(evaluator, "save_results", lambda _results, path: saved.append(path))
    assert evaluator.run_comparison_study({"good": "doc"}, tmp_path / "out.json")
    assert saved == [tmp_path / "out.json"]

    monkeypatch.setattr(evaluation, "_parse_arguments", lambda: argparse.Namespace(output=None))
    monkeypatch.setattr(evaluation, "_load_or_process_documents", lambda _args: {"doc": "text"})
    monkeypatch.setattr(evaluation.EmbeddingEvaluator, "run_comparison_study", lambda *_a, **_k: ["ok"])
    assert evaluation.main() == ["ok"]


def test_document_loading_and_pdf_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    process_pdf_documents = evaluation._process_pdf_documents
    documents = tmp_path / "documents.json"
    documents.write_text('{"doc": "text"}')
    assert evaluation._load_documents_from_file(documents) == {"doc": "text"}
    args = argparse.Namespace(documents=documents)
    assert evaluation._load_or_process_documents(args) == {"doc": "text"}
    monkeypatch.setattr(evaluation, "_process_pdf_documents", lambda: {"fallback": "text"})
    assert evaluation._load_or_process_documents(
        argparse.Namespace(documents=tmp_path / "missing.json")
    ) == {"fallback": "text"}

    monkeypatch.chdir(tmp_path)
    assert process_pdf_documents() == {}
    test_docs = tmp_path / "test_docs"
    test_docs.mkdir()
    assert process_pdf_documents() == {}
    pdf = test_docs / "book.pdf"
    pdf.write_bytes(b"x")
    monkeypatch.setattr(
        evaluation,
        "_process_pdf_files_with_vision",
        lambda _files, _logger: {"book": "text"},
    )
    assert process_pdf_documents() == {"book": "text"}
    monkeypatch.setattr(
        evaluation,
        "_process_pdf_files_with_vision",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("model")),
    )
    assert process_pdf_documents() == {}


def test_single_pdf_and_output_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    logger = SimpleNamespace(
        info=lambda *_a: None,
        warning=lambda *_a: None,
        exception=lambda *_a: None,
    )
    monkeypatch.setattr(
        "docling_japanese_books.processor.DocumentProcessor",
        lambda: SimpleNamespace(
            process_files=lambda _files: SimpleNamespace(success_count=1)
        ),
    )
    assert evaluation._process_single_pdf(pdf, logger) is None
    output = tmp_path / "output" / "book"
    output.mkdir(parents=True)
    markdown = output / "book.md"
    markdown.write_text("processed")
    assert evaluation._extract_processed_content(pdf, logger) == "processed"
    assert evaluation._process_single_pdf(pdf, logger) == "processed"
    markdown.write_text("   ")
    assert evaluation._extract_processed_content(pdf, logger) is None
    monkeypatch.setattr(
        "docling_japanese_books.processor.DocumentProcessor",
        lambda: SimpleNamespace(
            process_files=lambda _files: SimpleNamespace(success_count=0)
        ),
    )
    assert evaluation._process_single_pdf(pdf, logger) is None
    assert evaluation._process_pdf_files_with_vision([pdf], logger) == {}
    monkeypatch.setattr(
        "docling_japanese_books.processor.DocumentProcessor",
        lambda: (_ for _ in ()).throw(RuntimeError("bad")),
    )
    with pytest.raises(ValueError):
        evaluation._process_single_pdf(pdf, logger)
