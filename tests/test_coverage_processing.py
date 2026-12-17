import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from docling_japanese_books import processor
from docling_japanese_books.image_processor import ImageProcessor
from docling_japanese_books.processor import DocumentProcessor, ProcessingResults


class Logger:
    def __getattr__(self, _name: str):
        return lambda *_args, **_kwargs: None


def _processor() -> DocumentProcessor:
    instance = object.__new__(DocumentProcessor)
    instance.logger = Logger()
    instance.config = processor.config.model_copy(deep=True)
    instance._runtime_initialized = False
    instance._svg_success_count = 0
    instance._svg_failure_count = 0
    instance._svg_enabled = False
    return instance


def test_processor_runtime_initialization_and_boundaries(monkeypatch: pytest.MonkeyPatch):
    instance = _processor()
    calls: list[str] = []
    for name in ("_setup_docling", "_setup_chunker", "_setup_vector_db", "_setup_image_processor"):
        monkeypatch.setattr(instance, name, lambda name=name: calls.append(name))
    instance.initialize_runtime()
    instance.initialize_runtime()
    assert len(calls) == 4

    instance._svg_enabled = True
    instance._runtime_initialized = False
    monkeypatch.setattr(instance, "_setup_svg_converter", lambda: (_ for _ in ()).throw(OSError("x")))
    monkeypatch.setattr(instance, "close", lambda: calls.append("close"))
    with pytest.raises(OSError):
        instance.initialize_runtime()
    assert calls[-1] == "close"


def test_processor_setup_errors(monkeypatch: pytest.MonkeyPatch):
    instance = _processor()
    original_import = __import__

    def missing_chunker(name: str, *args: Any, **kwargs: Any):
        if name.endswith("hierarchical_chunker"):
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", missing_chunker)
    with pytest.raises(RuntimeError, match="not available"):
        instance._setup_chunker()
    monkeypatch.setattr("builtins.__import__", original_import)

    monkeypatch.setattr(
        "docling_japanese_books.processor.ImageProcessor",
        lambda *_a, **_k: (_ for _ in ()).throw(ImportError("missing")),
    )
    with pytest.raises(RuntimeError, match="dependencies"):
        instance._setup_image_processor()
    monkeypatch.setattr(
        "docling_japanese_books.processor.ImageProcessor",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad")),
    )
    with pytest.raises(RuntimeError, match="Failed to initialize"):
        instance._setup_image_processor()


def test_document_discovery_and_processing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    instance = _processor()
    assert instance.process_files([]) == ProcessingResults()
    with pytest.raises(FileNotFoundError):
        instance.discover_files(tmp_path / "missing")
    file_path = tmp_path / "file.txt"
    file_path.write_text("x")
    with pytest.raises(NotADirectoryError):
        instance.discover_files(file_path)
    supported = tmp_path / "doc.pdf"
    supported.write_bytes(b"pdf")
    instance.config.docling.max_file_size_mb = 0
    assert instance.discover_files(tmp_path) == []
    instance.config.docling.max_file_size_mb = 100
    assert supported in instance.discover_files(tmp_path)

    with pytest.raises(FileNotFoundError):
        instance.process_files([tmp_path / "missing.pdf"])
    with pytest.raises(ValueError):
        instance.process_files([tmp_path])
    monkeypatch.setattr(
        instance,
        "_process_batch",
        lambda _batch: ProcessingResults(success_count=1, errors=["e"]),
    )
    result = instance.process_files([supported, supported])
    assert result.success_count == 1 and result.errors == ["e"]


def test_batch_conversion_statuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    instance = _processor()
    file_path = tmp_path / "doc.pdf"
    file_path.write_text("x")
    instance._save_document = lambda _result: None

    def result(status: str):
        return SimpleNamespace(
            status=SimpleNamespace(name=status),
            input=SimpleNamespace(file=file_path),
            errors=[SimpleNamespace(error_message="warning")],
        )

    instance.converter = SimpleNamespace(
        convert_all=lambda *_a, **_k: [result("SUCCESS"), result("PARTIAL_SUCCESS"), result("FAILURE")]
    )
    stats = instance._process_batch([file_path])
    assert (stats.success_count, stats.partial_success_count, stats.failure_count) == (1, 1, 1)
    instance.converter = SimpleNamespace(
        convert_all=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert instance._process_batch([file_path]).failure_count == 1


def test_processor_image_and_chunk_enhancement():
    instance = _processor()
    extracted = [
        {
            "hash": "h",
            "filename": "h.png",
            "caption": "cap",
            "annotations": [{"text": "description"}],
            "svg_status": "success",
            "svg_filename": "h.svg",
            "svg_hash": "sh",
            "svg_relative_path": "doc/h.svg",
            "self_ref": "#/pictures/0",
        }
    ]
    instance.image_processor = SimpleNamespace(
        extract_and_store_images=lambda *_a: extracted,
        create_image_manifest=lambda *_a: None,
    )
    conv = SimpleNamespace(document=SimpleNamespace(pictures=[object()]))
    assert instance._process_images(conv, "doc") == extracted
    assert instance._svg_success_count == 1
    conv.document.pictures = []
    assert instance._process_images(conv, "doc") == []
    references = instance._create_image_refs_mapping(extracted)
    assert "#/pictures/0" in references
    text, metadata = instance._create_enhanced_chunks(
        [
            SimpleNamespace(text="", refs=[]),
            SimpleNamespace(text="chunk", refs=["#/pictures/0"]),
            SimpleNamespace(text="plain", refs=[]),
        ],
        extracted,
    )
    assert text[0].startswith("chunk") and metadata[0]["has_images"]
    assert "Image description" in instance._format_chunk_image(references["#/pictures/0"])


def test_processor_save_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    instance = _processor()
    instance.config.ensure_output_dirs()
    instance.config.output.output_formats = ["json", "markdown", "html", "jsonl"]
    image = SimpleNamespace(
        get_image_references_for_text=lambda _images: "refs",
        get_image_gallery_html=lambda _images: "<footer>gallery</footer>",
        analyze_japanese_content=lambda _annotations: {"has_japanese": True},
    )
    instance.image_processor = image

    raw = instance.config.get_output_path(instance.config.output.raw_output_dir)
    processed = instance.config.get_output_path(instance.config.output.processed_output_dir)
    chunks = instance.config.get_output_path(instance.config.output.chunks_output_dir)
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    chunks.mkdir(parents=True, exist_ok=True)

    document = SimpleNamespace(
        save_as_json=lambda path: path.write_text("{}"),
        export_to_markdown=lambda: "body",
        save_as_html=lambda path: path.write_text("<body></body>"),
    )
    conv = SimpleNamespace(document=document)
    extracted = [{"hash": "h", "annotations": [], "caption": "", "svg_status": "disabled"}]
    instance._save_output_formats(conv, "doc", extracted, ["chunk"], {"x": 1})
    assert (processed / "doc.md").exists()
    assert "gallery" in (processed / "doc.html").read_text()
    assert (chunks / "doc_chunks.jsonl").exists()

    document.save_as_html = lambda path: path.write_text("no body")
    instance._save_enhanced_html(document, "plain", [], processed)
    assert (processed / "plain.html").read_text() == "no body<footer>gallery</footer>"


def test_processor_save_document_traditional_and_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    instance = _processor()
    file_path = tmp_path / "doc.pdf"
    file_path.write_bytes(b"x")
    document = SimpleNamespace(export_to_markdown=lambda: "document")
    conv = SimpleNamespace(input=SimpleNamespace(file=file_path), document=document)
    instance._process_images = lambda *_a: []
    instance.chunker = SimpleNamespace(chunk=lambda _doc: [SimpleNamespace(text="chunk", refs=[])])
    instance.image_processor = SimpleNamespace(analyze_japanese_content=lambda _x: {})
    instance._save_output_formats = lambda *_a: None
    instance.vector_db = SimpleNamespace(
        insert_document=lambda **_kwargs: False,
        insert_document_with_late_chunking=lambda **_kwargs: False,
    )
    instance._svg_enabled = False
    instance._save_document(conv)
    instance.config.chunking.use_late_chunking = True
    instance._save_document(conv)
    instance._process_images = lambda *_a: (_ for _ in ()).throw(RuntimeError("bad image"))
    with pytest.raises(RuntimeError):
        instance._save_document(conv)


def _png_bytes() -> bytes:
    import io

    output = io.BytesIO()
    Image.new("RGB", (10, 8), "red").save(output, format="PNG")
    return output.getvalue()


def test_image_processor_extraction_and_svg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    image_processor = ImageProcessor()
    image_processor.config = processor.config.model_copy(deep=True)
    image_processor.config.output.output_base_dir = str(tmp_path)
    image_processor.config.output.images_output_dir = "images"
    picture = SimpleNamespace(
        image=SimpleNamespace(uri=f"data:image/png;base64,{base64.b64encode(_png_bytes()).decode()}"),
        annotations=[],
        self_ref="#/pictures/0",
        caption_text=lambda **_kwargs: "caption",
    )
    document = SimpleNamespace(pictures=[picture])
    extracted = image_processor.extract_and_store_images(document, "doc")
    assert extracted[0]["width"] == 10

    missing = SimpleNamespace(image=None, annotations=[], self_ref="x")
    assert image_processor._process_picture(missing, "doc", 0, tmp_path, document) is None
    picture.image.uri = "file:///does/not/exist"
    assert image_processor._extract_image_data(picture) is None
    picture.image.uri = "file://" + str(tmp_path / "source.png")
    (tmp_path / "source.png").write_bytes(_png_bytes())
    assert image_processor._extract_image_data(picture)
    picture.image.uri = "unsupported"
    assert image_processor._extract_image_data(picture) is None

    svg_path = tmp_path / "converted.svg"
    svg_path.write_text("<svg/>")
    image_processor.svg_client = SimpleNamespace(
        model="model",
        convert=lambda *_a: SimpleNamespace(
            success=True, svg_path=svg_path, svg_hash="hash", error=None
        ),
    )
    picture.image.uri = f"data:image/png;base64,{base64.b64encode(_png_bytes()).decode()}"
    assert image_processor._process_picture(picture, "doc", 1, tmp_path, document)["svg_status"] == "success"
    image_processor.svg_client = SimpleNamespace(
        model="model", convert=lambda *_a: SimpleNamespace(success=False, svg_path=None, error=None)
    )
    assert image_processor._process_picture(picture, "doc", 2, tmp_path, document)["svg_status"] == "failed"
    image_processor.svg_client = SimpleNamespace(
        model="model", convert=lambda *_a: (_ for _ in ()).throw(OSError("no"))
    )
    assert image_processor._process_picture(picture, "doc", 3, tmp_path, document)["svg_status"] == "failed"


def test_image_metadata_reports_and_japanese_analysis(tmp_path: Path):
    image_processor = ImageProcessor()
    image_processor.config = processor.config.model_copy(deep=True)
    image_processor.config.output.output_base_dir = str(tmp_path)
    images_dir = image_processor.config.get_output_path(image_processor.config.output.images_output_dir)
    (images_dir / "doc").mkdir(parents=True, exist_ok=True)
    image = {
        "document_id": "doc",
        "image_index": 1,
        "relative_path": "doc/a.png",
        "file_path": str(tmp_path / "a.png"),
        "filename": "a.png",
        "hash": "h",
        "caption": "caption",
        "annotations": [{"model": "m", "text": "日本語 kimono"}],
        "svg_status": "failed",
        "svg_error": "bad",
        "svg_relative_path": None,
    }
    image_processor.create_image_manifest("doc", [image])
    assert (images_dir / "doc" / "doc_manifest.json").exists()
    assert "Vision Model" in image_processor.get_legacy_image_references_for_text([image])
    assert image_processor.get_legacy_image_references_for_text([]) == ""
    assert "No images" in image_processor.get_image_references_for_text([])
    assert "SVG status" in image_processor.get_image_references_for_text([image])
    assert "image" in image_processor.get_image_gallery_html([image])
    assert image_processor.get_image_gallery_html([]) == ""
    analysis = image_processor.analyze_japanese_content(["日本語日本語日本語 kimono temple"])
    assert analysis["has_japanese"] and len(analysis["japanese_indicators"]) == 2
    assert not image_processor.analyze_japanese_content([])["has_japanese"]
    state = {"writing_system_detected": []}
    image_processor._check_japanese_indicators("vertical kanji", state)
    assert state["contains_japanese_text"]
    image_processor._check_layout_orientation("縦書き", state)
    assert state["layout_cues"]
    image_processor._check_cultural_elements("kimono", state)
