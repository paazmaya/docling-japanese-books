import io
import queue
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from docling_japanese_books import enhanced_chunking, image_processor, late_chunking, processor, svg_converter
from docling_japanese_books.svg_converter import SvgWorkerClient


def test_config_and_chunker_remaining_paths(monkeypatch: pytest.MonkeyPatch):
    config = processor.config.model_copy(deep=True)
    with pytest.raises(ValueError):
        config.chunking.get_model_config(" ")
    assert config.chunking.get_optimal_chunk_size("unknown") == 500
    assert config.chunking.get_fallback_strategies("unknown") == ["hybrid"]
    assert config.chunking.supports_late_chunking("unknown") is False
    assert config.chunking.get_task_for_model("unknown") is None
    config.chunking.chunking_strategy = "traditional"
    assert config.chunking.get_preferred_strategy("BAAI/bge-m3") == "traditional"

    chunker = enhanced_chunking.UniversalLateChunking("jina-embeddings-v4")
    class Fake:
        def __getitem__(self, _index: int):
            return object()

    fake = Fake()
    monkeypatch.setattr(enhanced_chunking, "SentenceTransformer", lambda *_a, **_k: fake)
    chunker.load_model()
    assert not chunker._supports_token_level
    assert chunker.chunk_document("。！？", 10)
    hybrid = enhanced_chunking.HybridChunkingStrategy("model", ["traditional"])
    with pytest.raises(RuntimeError):
        hybrid.traditional_chunking("x")
    hybrid.late_chunker.process_document = lambda *_a: (["late"], [np.array([1])])
    hybrid.strategies = ["late"]
    assert hybrid.process_chunks("x", 10)[0] == ["late"]


def test_late_chunking_backend_and_error_edges(monkeypatch: pytest.MonkeyPatch):
    instance = late_chunking.LateChunkingProcessor("model")
    assert instance.simple_sentence_chunker("。一二。三四", 5)
    instance.model = None
    instance.load_model = lambda: None
    with pytest.raises(RuntimeError, match="not loaded"):
        instance.document_to_token_embeddings("x")
    instance.model = object()
    instance._use_flag_model = True
    with pytest.raises(RuntimeError, match="encode"):
        instance.document_to_token_embeddings("x")
    instance._use_flag_model = False
    instance.tokenizer = None
    with pytest.raises(RuntimeError, match="Tokenizer"):
        instance.document_to_token_embeddings("x")

    class Inputs(dict[str, torch.Tensor]):
        def to(self, _device: torch.device):
            return self

    instance.tokenizer = lambda *_a, **_k: Inputs(input_ids=torch.arange(2).view(1, 2))
    instance.model = SimpleNamespace(
        encode=lambda values, **_kwargs: {"dense_vecs": np.ones((len(values), 2))}
    )
    encoded = instance.document_to_token_embeddings("ab")
    assert encoded.shape == (1, 1, 2)
    instance.model = object()
    with pytest.raises(RuntimeError, match="not supported"):
        instance.document_to_token_embeddings("ab")

    instance._use_flag_model = True
    instance.model = None
    with pytest.raises(RuntimeError, match="missing"):
        instance.late_chunking(torch.ones((1, 1, 2)), [(0, 1)], "x")
    instance._use_flag_model = False
    with pytest.raises(ValueError, match="Unsupported"):
        instance.late_chunking(
            torch.ones((1, 2, 2)), [(0, 1)], "x", max_length=3, pooling="sum"
        )
    assert instance.late_chunking(
        torch.ones((1, 2, 2)), [(0, 1)], "x", max_length=1
    ) == []

    instance.load_model = lambda: None
    instance.model = None
    with pytest.raises(RuntimeError):
        instance.compare_with_traditional("x", ["x"])
    instance.model = object()
    instance._use_flag_model = True
    instance.process_document = lambda _x: (["x"], [np.array([1])])
    with pytest.raises(RuntimeError, match="encode"):
        instance.compare_with_traditional("x", ["x"])
    instance._use_flag_model = False
    instance.tokenizer = None
    with pytest.raises(RuntimeError, match="Tokenizer"):
        instance.compare_with_traditional("x", ["x"])
    instance.tokenizer = object()
    with pytest.raises(RuntimeError, match="not supported"):
        instance.compare_with_traditional("x", ["x"])


def test_processor_setup_variants_and_close(monkeypatch: pytest.MonkeyPatch):
    instance = object.__new__(processor.DocumentProcessor)
    instance.logger = SimpleNamespace(
        info=lambda *_a, **_k: None,
        error=lambda *_a, **_k: None,
        debug=lambda *_a, **_k: None,
    )
    instance.config = processor.config.model_copy(deep=True)
    instance._svg_enabled = False

    monkeypatch.setattr(
        "builtins.__import__",
        lambda *_a, **_k: (_ for _ in ()).throw(ImportError("missing")),
    )
    with pytest.raises(RuntimeError, match="not available"):
        instance._setup_chunker()
    monkeypatch.undo()

    from docling_japanese_books import vector_db

    monkeypatch.setattr(
        vector_db, "QdrantVectorDB", lambda: (_ for _ in ()).throw(ConnectionError("db"))
    )
    with pytest.raises(RuntimeError, match="Cannot connect"):
        instance._setup_vector_db()
    instance.svg_client = SimpleNamespace(close=lambda: None)
    instance.vector_db = SimpleNamespace(close=lambda: None)
    instance.close()
    instance._svg_enabled = True
    instance.svg_client = SimpleNamespace(start=lambda: None, close=lambda: None)
    monkeypatch.setattr(
        processor, "SvgWorkerClient", lambda _settings: instance.svg_client
    )
    instance._setup_svg_converter()

    monkeypatch.setattr(
        processor,
        "DocumentConverter",
        lambda **kwargs: SimpleNamespace(options=kwargs),
    )
    instance.config.docling.artifacts_path = "."
    instance._setup_docling()
    assert instance.converter.options["format_options"]
    instance._ensure_directories()


def test_processor_metadata_and_output_edge_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    instance = object.__new__(processor.DocumentProcessor)
    instance.logger = SimpleNamespace(
        info=lambda *_a, **_k: None,
        warning=lambda *_a, **_k: None,
        error=lambda *_a, **_k: None,
        debug=lambda *_a, **_k: None,
    )
    instance.config = processor.config.model_copy(deep=True)
    instance.config.output.output_base_dir = str(tmp_path)
    instance.image_processor = SimpleNamespace(
        analyze_japanese_content=lambda _annotations: {"score": 1},
        get_image_references_for_text=lambda _images: "",
        get_image_gallery_html=lambda _images: "",
    )
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"x")
    metadata = instance._prepare_metadata(
        source,
        ["chunk"],
        [
            {
                "hash": "h",
                "annotations": [{"text": "日本語"}],
                "svg_status": "success",
                "svg_hash": "sh",
            }
        ],
    )
    assert metadata["svg_status"] == {"success": 1, "failed": 0}

    processed = tmp_path / "processed"
    processed.mkdir()
    document = SimpleNamespace(export_to_markdown=lambda: "body")
    instance._save_enhanced_markdown(document, "plain", [], processed)
    assert "body" in (processed / "plain.md").read_text()
    document.save_as_html = lambda path: path.write_text("<body></body>")
    instance._save_enhanced_html(document, "plain", [], processed)


def test_image_processor_exception_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    instance = image_processor.ImageProcessor()
    instance.config = processor.config.model_copy(deep=True)
    instance.config.output.output_base_dir = str(tmp_path)
    picture = SimpleNamespace(image=SimpleNamespace(uri="data:image/png;base64,bad"), annotations=[])
    assert instance._process_picture(picture, "doc", 0, tmp_path, object()) is None
    bad_picture = SimpleNamespace(image=None)
    bad_picture.annotations = SimpleNamespace(__iter__=lambda _self: (_ for _ in ()).throw(RuntimeError("bad")))
    assert instance._extract_annotations(bad_picture) == []
    picture.image = SimpleNamespace(uri=object())
    assert instance._extract_image_data(picture) is None
    monkeypatch.setattr(instance, "_process_picture", lambda *_a: (_ for _ in ()).throw(RuntimeError("bad")))
    assert instance.extract_and_store_images(SimpleNamespace(pictures=[object()]), "doc") == []
    instance.create_image_manifest("missing", [])


class FakeProcess:
    def __init__(self, *, running: bool = True, stdin: Any = None, stdout: Any = None) -> None:
        self.stdin = stdin or io.StringIO()
        self.stdout = stdout or io.StringIO()
        self.running = running
        self.waits = 0
        self.terminated = False
        self.killed = False

    def poll(self):
        return None if self.running else 0

    def wait(self, timeout: int | None = None):
        self.waits += 1
        return 0

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


def _client(tmp_path: Path) -> SvgWorkerClient:
    settings = processor.config.svg.model_copy(deep=True)
    settings.worker_python = str(tmp_path / "python")
    settings.worker_script = str(tmp_path / "worker.py")
    return SvgWorkerClient(settings)


def test_svg_validation_and_protocol_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert svg_converter._validate_svg_element(SimpleNamespace(tag=1, attrib={})) is None
    svg_converter._validate_url_reference("fill:url('#paint')")
    with pytest.raises(svg_converter.SvgValidationError):
        svg_converter._validate_url_reference("fill:url('https://example.com')")
    with pytest.raises(svg_converter.SvgValidationError):
        svg_converter.validate_svg("x" * (svg_converter._MAX_SVG_BYTES + 1))
    with pytest.raises(svg_converter.SvgValidationError):
        svg_converter.validate_svg("<svg><")
    with pytest.raises(svg_converter.SvgValidationError):
        svg_converter.validate_svg("<svg><script/></svg>")
    monkeypatch.setattr(svg_converter, "_MAX_SVG_ELEMENTS", 1)
    with pytest.raises(svg_converter.SvgValidationError):
        svg_converter.validate_svg("<svg><g/></svg>")
    monkeypatch.undo()
    assert "svg" in svg_converter.validate_svg('<svg xmlns="urn:test"><g/></svg>')

    client = _client(tmp_path)
    client._responses.put({"event": "worker_exited"})
    client._read_responses(io.StringIO('bad json\n{"event":"ready"}\n[]\n'))
    assert not client._responses.empty()
    with pytest.raises(TimeoutError):
        _client(tmp_path)._get_response(0)


def test_svg_worker_start_convert_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    python = tmp_path / "python"
    worker = tmp_path / "worker.py"
    python.write_text("python")
    python.chmod(0o700)
    worker.write_text("worker")
    client = _client(tmp_path)
    process = FakeProcess(stdin=io.StringIO(), stdout=io.StringIO())
    monkeypatch.setattr(svg_converter.subprocess, "Popen", lambda *_a, **_k: process)
    monkeypatch.setattr(
        svg_converter.threading,
        "Thread",
        lambda **_kwargs: SimpleNamespace(start=lambda: None, is_alive=lambda: False, join=lambda **_kw: None),
    )
    client._responses.put({"event": "ready"})
    client.start()
    client.start()
    assert client.model == client.settings.model
    with client:
        pass

    client = _client(tmp_path)
    client._process = process
    monkeypatch.setattr(client, "_send", lambda _payload: None)
    monkeypatch.setattr(client, "_get_response", lambda _timeout: {"event": "worker_exited"})
    assert not client.convert(tmp_path / "image.png", tmp_path / "out.svg").success
    monkeypatch.setattr(client, "_get_response", lambda _timeout: {"id": "wrong"})
    assert not client.convert(tmp_path / "image.png", tmp_path / "out.svg").success
    monkeypatch.setattr(svg_converter.uuid, "uuid4", lambda: SimpleNamespace(hex="id"))
    monkeypatch.setattr(client, "_get_response", lambda _timeout: {"id": "id", "success": False})
    assert not client.convert(tmp_path / "image.png", tmp_path / "out.svg").success
    monkeypatch.setattr(
        client,
        "_get_response",
        lambda _timeout: {"id": "id", "success": True, "svg": "<svg/>"},
    )
    assert client.convert(tmp_path / "image.png", tmp_path / "out.svg").success
    process.stdin = None
    client._send = SvgWorkerClient._send.__get__(client)
    with pytest.raises(RuntimeError):
        client._send({})

    client._process = FakeProcess(running=True)
    client._closed = False
    client._reader = SimpleNamespace(is_alive=lambda: True, join=lambda **_kw: None)
    monkeypatch.setattr(client, "_send", lambda _payload: (_ for _ in ()).throw(OSError("no")))
    client.close()
    assert client._process is None
