"""Tests for the Granite Docling v2 pipeline configuration."""

import json
import os
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import VlmConvertOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline

from docling_japanese_books.config import Config
from docling_japanese_books.processor import DocumentProcessor


def test_granite_v2_pipeline_options() -> None:
    processor = DocumentProcessor.__new__(DocumentProcessor)
    processor.config = Config()

    options = processor._create_pipeline_options()

    assert isinstance(options.vlm_options, VlmConvertOptions)
    assert (
        options.vlm_options.model_spec.default_repo_id
        == "ibm-granite/granite-docling-v2-2b"
    )
    assert options.vlm_options.page_prompt() == "<doclang> [<detailed>]"
    assert options.vlm_options.engine_options.engine_type.value == "auto_inline"
    assert str(options.accelerator_options.device) == "auto"
    assert options.generate_page_images is True
    assert options.generate_picture_images is True
    assert options.images_scale == 2.0


def test_chunks_export_as_valid_jsonl(tmp_path: Path) -> None:
    processor = DocumentProcessor.__new__(DocumentProcessor)
    metadata = {"conversion_model": "ibm-granite/granite-docling-v2-2b"}

    processor._save_chunks_jsonl(
        "日本語",
        ["first", "二番目"],
        metadata,
        [],
        tmp_path,
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "日本語_chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert records[0]["text"] == "first"
    assert records[1]["text"] == "二番目"
    assert records[1]["chunk_index"] == 1


def test_svg_chunk_enhancement_uses_both_asset_types() -> None:
    processor = DocumentProcessor.__new__(DocumentProcessor)
    chunk_images = [
        {
            "hash": "abc",
            "caption": "Diagram",
            "annotations": [],
            "svg_status": "success",
            "svg_filename": "abc.svg",
        }
    ]

    text = processor._enhance_chunk_with_images("Context", chunk_images)

    assert "[Image: abc.png - Diagram]" in text
    assert "[SVG: abc.svg]" in text


@pytest.mark.model_smoke
@pytest.mark.skipif(
    os.getenv("DOCLING_RUN_MODEL_SMOKE") != "1",
    reason="set DOCLING_RUN_MODEL_SMOKE=1 to download and run Granite Docling v2 2B",
)
def test_real_granite_conversion_one_page(tmp_path: Path) -> None:
    processor = DocumentProcessor.__new__(DocumentProcessor)
    processor.config = Config()
    options = processor._create_pipeline_options()
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=options,
            )
        }
    )
    one_page_pdf = tmp_path / "one-page.pdf"
    source = pdfium.PdfDocument("test_docs/toyoma-okugi1956.pdf")
    subset = pdfium.PdfDocument.new()
    try:
        subset.import_pages(source, pages=[0])
        subset.save(one_page_pdf)
    finally:
        subset.close()
        source.close()

    result = converter.convert(
        one_page_pdf,
        max_num_pages=1,
        raises_on_error=False,
    )

    assert result.document.export_to_markdown().strip()
