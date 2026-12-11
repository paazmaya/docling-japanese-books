"""Document processor using Docling's Granite Docling v2 VLM pipeline."""

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    DocLangOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.vlm_prompts import DocLangTask
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)
from docling.pipeline.vlm_pipeline import VlmPipeline
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)

from .config import config
from .image_processor import ImageAnnotation, ImageMetadata, ImageProcessor
from .svg_converter import SvgWorkerClient


@dataclass
class ProcessingResults:
    """Results from document processing."""

    success_count: int = 0
    partial_success_count: int = 0
    failure_count: int = 0
    total_time: float = 0.0
    svg_success_count: int = 0
    svg_failure_count: int = 0
    errors: list[str] = field(default_factory=list)


class DocumentProcessor:
    """Main document processor using Docling."""

    def __init__(
        self,
        initialize_runtime: bool = True,
        enable_svg: bool | None = None,
    ) -> None:
        """Initialize processor with preconfigured settings for Japanese documents."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        self._runtime_initialized = False
        self._svg_success_count = 0
        self._svg_failure_count = 0
        self._svg_enabled = (
            self.config.svg.enabled if enable_svg is None else enable_svg
        )
        if initialize_runtime:
            self.initialize_runtime()
        self._ensure_directories()

    def initialize_runtime(self) -> None:
        """Initialize model and database resources only when processing starts."""
        if self._runtime_initialized:
            return
        try:
            if self._svg_enabled:
                self._setup_svg_converter()
            self._setup_docling()
            self._setup_chunker()
            self._setup_vector_db()
            self._setup_image_processor()
        except Exception:
            self.close()
            raise
        self._runtime_initialized = True

    def close(self) -> None:
        """Release persistent runtime resources."""
        if hasattr(self, "svg_client"):
            self.svg_client.close()
        if hasattr(self, "vector_db"):
            self.vector_db.close()

    def _setup_chunker(self) -> None:
        """Initialize hierarchical document chunker."""
        try:
            from docling_core.transforms.chunker.hierarchical_chunker import (
                HierarchicalChunker,
            )

            self.chunker = HierarchicalChunker()
            self.logger.info("Document chunker initialized")
        except ImportError as e:
            self.logger.error(f"Failed to import HierarchicalChunker: {e}")
            raise RuntimeError(
                "HierarchicalChunker is not available. Please install required dependencies."
            ) from e
        except Exception as e:
            self.logger.error(f"Unexpected error initializing chunker: {e}")
            raise RuntimeError(f"Failed to initialize document chunker: {e}") from e

    def _setup_vector_db(self) -> None:
        """Initialize the Qdrant vector database connection."""
        try:
            from .vector_db import QdrantVectorDB

            self.vector_db = QdrantVectorDB()
            self.logger.info("Qdrant vector database initialized")
        except ConnectionError as e:
            self.logger.error(f"Failed to connect to vector database: {e}")
            raise RuntimeError(
                "Cannot connect to vector database. Please check database configuration."
            ) from e
        except ImportError as e:
            self.logger.error(f"Vector database dependencies missing: {e}")
            raise RuntimeError(
                "Vector database dependencies not installed. Please install required packages."
            ) from e
        except Exception as e:
            self.logger.error(f"Unexpected error initializing vector database: {e}")
            raise RuntimeError(f"Failed to initialize vector database: {e}") from e

    def _setup_image_processor(self) -> None:
        """Initialize image extraction and annotation processor."""
        try:
            self.image_processor = ImageProcessor(
                self.svg_client if self._svg_enabled else None
            )
            self.logger.info("Image processor initialized")
        except ImportError as e:
            self.logger.error(f"Image processing dependencies missing: {e}")
            raise RuntimeError(
                "Image processing dependencies not installed. Please install required packages."
            ) from e
        except Exception as e:
            self.logger.error(f"Unexpected error initializing image processor: {e}")
            raise RuntimeError(f"Failed to initialize image processor: {e}") from e

    def _setup_svg_converter(self) -> None:
        """Start and validate the isolated Unlimited-SVG worker."""
        try:
            self.svg_client = SvgWorkerClient(self.config.svg)
            self.svg_client.start()
            self.logger.info("Unlimited-SVG worker initialized")
        except Exception:
            if hasattr(self, "svg_client"):
                self.svg_client.close()
            raise

    def _setup_docling(self) -> None:
        """Configure Docling's end-to-end Granite v2 conversion pipeline."""
        pipeline_options = self._create_pipeline_options()
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_cls=VlmPipeline,
                    pipeline_options=pipeline_options,
                ),
                InputFormat.IMAGE: ImageFormatOption(
                    pipeline_cls=VlmPipeline,
                    pipeline_options=pipeline_options,
                ),
            }
        )
        self.logger.info(
            "Docling converter initialized with %s",
            self.config.docling.vlm_model,
        )

    def _create_pipeline_options(self) -> VlmPipelineOptions:
        """Create native Granite Docling v2 pipeline options."""
        tasks = [DocLangTask(task) for task in self.config.docling.vlm_tasks]
        vlm_options = VlmConvertOptions.from_preset(
            self.config.docling.vlm_preset,
            doclang=DocLangOptions(tasks=tasks),
        )
        artifacts_path = Path(self.config.docling.artifacts_path).resolve()
        artifacts_path.mkdir(parents=True, exist_ok=True)

        return VlmPipelineOptions(
            artifacts_path=artifacts_path,
            vlm_options=vlm_options,
            generate_page_images=self.config.docling.generate_page_images,
            generate_picture_images=True,
            images_scale=self.config.docling.images_scale,
        )

    def _ensure_directories(self) -> None:
        """Create required output directories."""
        self.config.ensure_output_dirs()
        self.logger.debug("Output directories ensured")

    def discover_files(self, directory: Path) -> list[Path]:
        """Find supported files recursively, filtering by size limits."""
        if not directory.exists():
            raise FileNotFoundError(f"Directory does not exist: {directory}")

        if not directory.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {directory}")

        files = []

        try:
            for file_path in directory.rglob("*"):
                if file_path.is_file() and self.config.is_supported_file(file_path):
                    file_size_mb = file_path.stat().st_size / (1024 * 1024)
                    if file_size_mb > self.config.docling.max_file_size_mb:
                        self.logger.warning(
                            f"Skipping {file_path}: size {file_size_mb:.1f}MB exceeds limit"
                        )
                        continue

                    files.append(file_path)
        except OSError as e:
            self.logger.error(f"Error accessing files in {directory}: {e}")
            raise RuntimeError(f"Failed to scan directory {directory}: {e}") from e

        self.logger.info(f"Discovered {len(files)} supported files")
        return files

    def process_files(self, files: list[Path]) -> ProcessingResults:
        """Process files in batches with progress tracking."""
        if not files:
            self.logger.warning("No files provided for processing")
            return ProcessingResults()

        self._svg_success_count = 0
        self._svg_failure_count = 0

        # Validate that all files exist and are readable
        for file_path in files:
            if not file_path.exists():
                raise FileNotFoundError(f"File does not exist: {file_path}")
            if not file_path.is_file():
                raise ValueError(f"Path is not a file: {file_path}")

        results = ProcessingResults()
        start_time = time.time()

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
        ) as progress:
            task = progress.add_task("Processing documents...", total=len(files))
            batch_size = self.config.processing.batch_size
            for i in range(0, len(files), batch_size):
                batch = files[i : i + batch_size]
                batch_results = self._process_batch(batch)

                results.success_count += batch_results.success_count
                results.partial_success_count += batch_results.partial_success_count
                results.failure_count += batch_results.failure_count
                results.errors.extend(batch_results.errors)
                progress.update(task, advance=len(batch))

        results.total_time = time.time() - start_time
        results.svg_success_count = self._svg_success_count
        results.svg_failure_count = self._svg_failure_count
        self.logger.info(f"Processing completed in {results.total_time:.2f}s")
        return results

    def _process_batch(self, files: list[Path]) -> ProcessingResults:
        """Convert batch of documents via Docling with error handling."""
        results = ProcessingResults()

        try:
            conv_results = self.converter.convert_all(
                files,
                raises_on_error=False,
                max_num_pages=self.config.docling.max_num_pages,
                max_file_size=self.config.docling.max_file_size_mb * 1024 * 1024,
            )
            for conv_result in conv_results:
                if conv_result.status.name == "SUCCESS":
                    results.success_count += 1
                    self._save_document(conv_result)
                elif conv_result.status.name == "PARTIAL_SUCCESS":
                    results.partial_success_count += 1
                    self._save_document(conv_result)
                    for error in conv_result.errors:
                        error_msg = f"{conv_result.input.file}: {error.error_message}"
                        results.errors.append(error_msg)
                        self.logger.warning(error_msg)
                else:
                    results.failure_count += 1
                    error_msg = f"Failed to process {conv_result.input.file}"
                    results.errors.append(error_msg)
                    self.logger.error(error_msg)

        except Exception as e:
            results.failure_count += len(files)
            error_msg = f"Batch processing failed: {e}"
            results.errors.append(error_msg)
            self.logger.error(error_msg)

        return results

    def _process_images(
        self, conv_result: Any, doc_filename: str
    ) -> list[ImageMetadata]:
        """Extract and store images produced by the DocLang conversion."""
        extracted_images: list[ImageMetadata] = []
        if conv_result.document.pictures:
            extracted_images = self.image_processor.extract_and_store_images(
                conv_result.document, doc_filename
            )
            self._svg_success_count += sum(
                image.get("svg_status") == "success" for image in extracted_images
            )
            self._svg_failure_count += sum(
                image.get("svg_status") == "failed" for image in extracted_images
            )
            if extracted_images:
                self.image_processor.create_image_manifest(
                    doc_filename, extracted_images
                )
                self.logger.info(
                    f"Processed {len(extracted_images)} images for {doc_filename}"
                )
        return extracted_images

    def _create_image_refs_mapping(
        self, extracted_images: list[ImageMetadata]
    ) -> dict[str, dict[str, Any]]:
        """Map image self-references to metadata for chunk enhancement."""
        image_refs: dict[str, dict[str, Any]] = {}
        if extracted_images:
            for img in extracted_images:
                if img.get("self_ref"):
                    image_refs[img["self_ref"]] = {
                        "hash": img["hash"],
                        "filename": img["filename"],
                        "caption": img.get("caption", ""),
                        "annotations": img.get("annotations", []),
                        "svg_status": img.get("svg_status", "disabled"),
                        "svg_filename": img.get("svg_filename"),
                        "svg_hash": img.get("svg_hash"),
                        "svg_relative_path": img.get("svg_relative_path"),
                    }
        return image_refs

    def _enhance_chunk_with_images(
        self, chunk_text: str, chunk_images: list[dict[str, Any]]
    ) -> str:
        """Append image references and vision annotations to chunk text."""
        image_text = [self._format_chunk_image(img) for img in chunk_images]
        return "\n".join([chunk_text, *image_text])

    @staticmethod
    def _format_chunk_image(img_info: dict[str, Any]) -> str:
        lines = [f"[Image: {img_info['hash']}.png"]
        if img_info["caption"]:
            lines[-1] += f" - {img_info['caption']}"
        lines[-1] += "]"
        if img_info.get("svg_status") == "success" and img_info.get("svg_filename"):
            lines.append(f"[SVG: {img_info['svg_filename']}]")
        for annotation in img_info["annotations"][:2]:
            if isinstance(annotation, dict) and "text" in annotation:
                lines.append(f"Image description: {annotation['text'][:200]}")
        return "\n".join(lines)

    def _create_enhanced_chunks(
        self, chunks: Any, extracted_images: list[ImageMetadata]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Generate text chunks enriched with image information and metadata."""
        chunk_texts = []
        chunk_metadata = []

        image_refs = self._create_image_refs_mapping(extracted_images)

        for chunk in chunks:
            if not chunk.text.strip():
                continue

            chunk_images = []
            if hasattr(chunk, "refs") and chunk.refs and image_refs:
                for ref in chunk.refs:
                    if ref in image_refs:
                        chunk_images.append(image_refs[ref])
            enhanced_text = self._enhance_chunk_with_images(chunk.text, chunk_images)

            chunk_texts.append(enhanced_text)
            chunk_metadata.append(
                {
                    "original_text": chunk.text,
                    "images": chunk_images,
                    "has_images": len(chunk_images) > 0,
                }
            )

        return chunk_texts, chunk_metadata

    def _prepare_metadata(
        self,
        file_path: Path,
        chunk_texts: list[str],
        extracted_images: list[ImageMetadata],
    ) -> dict[str, Any]:
        """Create document metadata with processing stats and Japanese content analysis."""
        metadata: dict[str, Any] = {
            "file_path": str(file_path),
            "file_size": file_path.stat().st_size,
            "processed_at": datetime.now().isoformat(),
            "processing_time": time.time(),
            "num_chunks": len(chunk_texts),
            "num_images": len(extracted_images),
            "has_images": len(extracted_images) > 0,
            "conversion_model": self.config.docling.vlm_model,
            "image_hashes": [image["hash"] for image in extracted_images],
            "svg_hashes": [
                image["svg_hash"]
                for image in extracted_images
                if image.get("svg_status") == "success" and image.get("svg_hash")
            ],
            "svg_status": {
                "success": sum(
                    image.get("svg_status") == "success" for image in extracted_images
                ),
                "failed": sum(
                    image.get("svg_status") == "failed" for image in extracted_images
                ),
            },
        }

        if extracted_images:
            all_annotations: list[ImageAnnotation] = []
            for img in extracted_images:
                all_annotations.extend(img.get("annotations", []))
            japanese_analysis = self.image_processor.analyze_japanese_content(
                all_annotations
            )
            metadata["japanese_content_analysis"] = japanese_analysis

        return metadata

    def _save_output_formats(
        self, conv_result, doc_filename, extracted_images, chunk_texts, metadata
    ):
        """Export document to configured formats (JSON, Markdown, JSONL)."""
        raw_dir = self.config.get_output_path(self.config.output.raw_output_dir)
        processed_dir = self.config.get_output_path(
            self.config.output.processed_output_dir
        )
        chunks_dir = self.config.get_output_path(self.config.output.chunks_output_dir)

        for output_format in self.config.output.output_formats:
            if output_format == "json":
                conv_result.document.save_as_json(raw_dir / f"{doc_filename}.json")
            elif output_format == "markdown":
                self._save_enhanced_markdown(
                    conv_result.document, doc_filename, extracted_images, processed_dir
                )
            elif output_format == "html":
                self._save_enhanced_html(
                    conv_result.document, doc_filename, extracted_images, processed_dir
                )
            elif output_format == "jsonl":
                self._save_chunks_jsonl(
                    doc_filename, chunk_texts, metadata, extracted_images, chunks_dir
                )

    def _save_enhanced_markdown(
        self, document, doc_filename, extracted_images, processed_dir
    ):
        """Export markdown with appended image reference section."""
        markdown_content = document.export_to_markdown()
        if extracted_images:
            image_refs = self.image_processor.get_image_references_for_text(
                extracted_images
            )
            markdown_content += f"\n\n## Extracted Images\n\n{image_refs}"

        markdown_path = processed_dir / f"{doc_filename}.md"
        with markdown_path.open("w", encoding="utf-8") as f:
            f.write(markdown_content)

    def _save_enhanced_html(
        self, document, doc_filename, extracted_images, processed_dir
    ):
        """Export HTML and append a gallery of extracted image assets."""
        html_path = processed_dir / f"{doc_filename}.html"
        document.save_as_html(html_path)
        gallery = self.image_processor.get_image_gallery_html(extracted_images)
        if not gallery:
            return

        html_content = html_path.read_text(encoding="utf-8")
        if "</body>" in html_content:
            html_content = html_content.replace("</body>", f"{gallery}</body>", 1)
        else:
            html_content += gallery
        html_path.write_text(html_content, encoding="utf-8")

    def _save_chunks_jsonl(
        self, doc_filename, chunk_texts, metadata, extracted_images, chunks_dir
    ):
        """Export chunks to JSONL format with metadata and image associations."""
        jsonl_path = chunks_dir / f"{doc_filename}_chunks.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for i, chunk_text in enumerate(chunk_texts):
                chunk_data = {
                    "document_id": doc_filename,
                    "chunk_index": i,
                    "text": chunk_text,
                    "metadata": metadata,
                    "images": extracted_images,
                }
                f.write(json.dumps(chunk_data, ensure_ascii=False) + "\n")

    def _save_document(self, conv_result: Any) -> None:
        """Process document with Late Chunking, save outputs, and store in vector database."""
        doc_filename = conv_result.input.file.stem
        file_path = conv_result.input.file

        try:
            extracted_images = self._process_images(conv_result, doc_filename)
            use_late_chunking = (
                hasattr(self.config.chunking, "use_late_chunking")
                and self.config.chunking.use_late_chunking
            )

            if use_late_chunking:
                chunks = list(self.chunker.chunk(conv_result.document))
                chunk_texts, chunk_metadata = self._create_enhanced_chunks(
                    chunks, extracted_images
                )
                full_text = conv_result.document.export_to_markdown()
                metadata = self._prepare_metadata(
                    file_path, chunk_texts, extracted_images
                )
                success = self.vector_db.insert_document_with_late_chunking(
                    doc_id=doc_filename,
                    full_document=full_text,
                    metadata=metadata,
                    max_chunk_length=800,
                )

                if success:
                    self.logger.info(
                        f"Stored document using Late Chunking for {doc_filename}"
                    )
                else:
                    self.logger.warning(
                        f"Failed to store document with Late Chunking for {doc_filename}"
                    )

            else:
                chunks = list(self.chunker.chunk(conv_result.document))
                chunk_texts, chunk_metadata = self._create_enhanced_chunks(
                    chunks, extracted_images
                )
                metadata = self._prepare_metadata(
                    file_path, chunk_texts, extracted_images
                )
                if chunk_texts:
                    success = self.vector_db.insert_document(
                        doc_id=doc_filename,
                        text_chunks=chunk_texts,
                        metadata=metadata,
                        chunk_metadata=chunk_metadata,
                    )
                    if success:
                        self.logger.info(
                            f"Stored {len(chunk_texts)} traditional chunks in vector DB for {doc_filename}"
                        )
                    else:
                        self.logger.warning(
                            f"Failed to store chunks in vector DB for {doc_filename}"
                        )

            self._save_output_formats(
                conv_result, doc_filename, extracted_images, chunk_texts, metadata
            )

            self.logger.debug(
                f"Saved document with {len(extracted_images)} images: {doc_filename}"
            )

        except Exception as e:
            self.logger.error(f"Failed to save document {doc_filename}: {e}")
            raise
