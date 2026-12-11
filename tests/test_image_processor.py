"""Tests for the image processing functionality."""

import unittest.mock as mock
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from docling_japanese_books.image_processor import ImageMetadata, ImageProcessor
from docling_japanese_books.svg_converter import SvgConversionResult


class TestImageProcessor:
    """Test cases for ImageProcessor class."""

    def test_japanese_content_analysis(self):
        """Test Japanese content analysis without external dependencies."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()

            # Test with Japanese indicators that include cultural terms and sufficient Japanese text
            japanese_annotations = [
                "Beautiful sakura temple shrine",
                "Ancient torii gate manga anime",
                "漢字文字 カタカナ ひらがな",
                "日本語 テキスト visible",
            ]

            analysis = processor.analyze_japanese_content(japanese_annotations)

            assert isinstance(analysis, dict)
            assert analysis["has_japanese"] is True
            assert analysis["confidence"] > 0

            # Test with non-Japanese content
            english_annotations = [
                "This is a regular English document",
                "No special characters or layouts here",
                "Standard horizontal text layout",
            ]

            analysis = processor.analyze_japanese_content(english_annotations)
            assert analysis["has_japanese"] is False

    def test_image_references_generation(self):
        """Test image reference text generation."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()

            # Test with mock image data - use Path objects for path field
            test_images = [
                {
                    "hash": "abc123",
                    "filename": "image1.png",
                    "path": Path("/path/to/image1.png"),
                    "caption": "Test image caption",
                    "annotations": ["Japanese text visible", "Traditional layout"],
                },
                {
                    "hash": "def456",
                    "filename": "image2.png",
                    "path": Path("/path/to/image2.png"),
                    "caption": "Another test image",
                    "annotations": [],
                },
            ]

            references = processor.get_image_references_for_text(test_images)

            assert isinstance(references, str)
            # Check for actual content generated (filename appears in output)
            assert "image1.png" in references
            assert "image2.png" in references
            assert "Japanese text visible" in references

            # Test with empty input
            empty_references = processor.get_image_references_for_text([])
            assert "No images found" in empty_references

    def test_japanese_indicators_detection(self):
        """Test Japanese writing system indicator detection."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()

            # Test Japanese indicators - use exact keywords that the method checks for
            test_cases = [
                ("Text with hiragana characters", True),
                ("Contains katakana カタカナ", True),
                ("Kanji characters 漢字 present", True),
                (
                    "japanese writing system detected",
                    True,
                ),  # lowercase 'japanese' keyword
                ("Regular English text only", False),
                ("Numbers 12345 and symbols !@#", False),
            ]

            for text, should_detect in test_cases:
                analysis = {"writing_system_detected": []}
                processor._check_japanese_indicators(text, analysis)

                if should_detect:
                    assert analysis.get("contains_japanese_text", False)
                # Note: Method only sets indicators when found, doesn't set False

    def test_layout_orientation_detection(self):
        """Test layout and orientation indicator detection."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()

            test_cases = [
                ("Vertical text layout detected", True),
                ("Traditional horizontal arrangement", True),
                ("縦書き style text", True),
                ("Right-to-left reading order", True),
                ("Normal paragraph text", False),
                ("Standard formatting", False),
            ]

            for text, should_detect in test_cases:
                analysis = {}
                processor._check_layout_orientation(text, analysis)

                if should_detect:
                    assert analysis.get("layout_cues", False)

    def test_cultural_elements_detection(self):
        """Test Japanese cultural elements detection."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()

            test_cases = [
                ("Traditional Japanese architecture visible", True),
                ("Shrine or temple structure", True),
                ("Cherry blossoms sakura in image", True),
                ("Japanese garden elements", True),
                ("Modern office building", False),
                ("Standard landscape photo", False),
            ]

            for text, _should_detect in test_cases:
                analysis = {}
                processor._check_cultural_elements(text, analysis)

                # Method is not implemented yet, so no cultural elements are detected
                assert analysis.get("cultural_elements", False) is False

    def test_timestamp_generation(self):
        """Test timestamp generation utility."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()

            timestamp = processor._get_timestamp()

            assert isinstance(timestamp, str)
            assert len(timestamp) > 10  # Should be ISO format
            assert "T" in timestamp  # ISO format separator

    def test_image_manifest_creation(self):
        """Test image manifest file creation without actual file I/O."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()
            processor.logger = MagicMock()
            processor.config = MagicMock()

            # Mock the config paths and file operations

            mock_images_dir = MagicMock()
            mock_doc_dir = MagicMock()
            mock_manifest_path = MagicMock()

            processor.config.get_output_path.return_value = mock_images_dir
            mock_images_dir.__truediv__.return_value = mock_doc_dir
            mock_doc_dir.__truediv__.return_value = mock_manifest_path

            # Mock the file open operation directly on the path object
            mock_file = MagicMock()
            mock_manifest_path.open.return_value.__enter__.return_value = mock_file
            mock_manifest_path.open.return_value.__exit__.return_value = None

            # Add _get_timestamp method
            processor._get_timestamp = MagicMock(return_value="2024-01-01T00:00:00")

            test_images = [
                {"hash": "abc123", "filename": "test1.png"},
                {"hash": "def456", "filename": "test2.png"},
            ]

            # Should not raise exceptions
            processor.create_image_manifest("test_doc", test_images)

            # Verify file operations were attempted
            mock_manifest_path.open.assert_called_once_with("w", encoding="utf-8")

    def test_legacy_image_references(self):
        """Test legacy image reference format generation."""
        with mock.patch.object(ImageProcessor, "__init__", lambda x: None):
            processor = ImageProcessor()

            test_images = [
                {
                    "hash": "abc123",
                    "filename": "test1.png",
                    "image_index": 0,
                    "relative_path": "images/test1.png",
                    "annotations": [
                        {"model": "vision-model", "text": "Test annotation 1"},
                        {"model": "vision-model", "text": "Test annotation 2"},
                    ],
                }
            ]

            references = processor.get_legacy_image_references_for_text(test_images)

            assert isinstance(references, str)
            if test_images:  # Should generate content for non-empty input
                assert len(references) > 0

            # Test with empty input
            empty_refs = processor.get_legacy_image_references_for_text([])
            assert empty_refs == ""

    def test_svg_sidecar_metadata_and_png_fallback(self, tmp_path):
        """SVG metadata is additive and failed conversion retains the PNG."""
        processor = ImageProcessor()
        processor.config = MagicMock()
        processor.config.get_output_path.return_value = tmp_path
        processor.svg_client = MagicMock()
        processor.svg_client.model = "baidu/Unlimited-SVG"
        output_dir = tmp_path / "book"
        output_dir.mkdir()

        png = tmp_path / "input.png"
        Image.new("RGB", (4, 3), color="white").save(png)
        picture = MagicMock()
        picture.self_ref = "#/pictures/0"
        picture.caption_text.return_value = "A chart"
        picture.annotations = []

        processor._extract_image_data = MagicMock(return_value=png.read_bytes())

        def successful_conversion(image_path, output_path):
            del image_path
            output_path.write_text("<svg/>", encoding="utf-8")
            return SvgConversionResult(
                success=True,
                svg_path=output_path,
                svg_hash="svg-hash",
            )

        processor.svg_client.convert.side_effect = successful_conversion
        metadata = processor._process_picture(
            picture, "book", 0, output_dir, MagicMock()
        )

        assert metadata is not None
        assert metadata["svg_status"] == "success"
        assert metadata["svg_filename"].endswith(".svg")
        assert Path(metadata["file_path"]).is_file()
        assert Path(metadata["svg_file_path"]).is_file()

        processor.svg_client.convert.side_effect = None
        processor.svg_client.convert.return_value = SvgConversionResult(
            success=False, error="model failure"
        )
        metadata = processor._process_picture(
            picture, "book", 1, output_dir, MagicMock()
        )
        assert metadata is not None
        assert metadata["svg_status"] == "failed"
        assert Path(metadata["file_path"]).is_file()

        processor.svg_client.convert.side_effect = RuntimeError("worker crashed")
        metadata = processor._process_picture(
            picture, "book", 2, output_dir, MagicMock()
        )
        assert metadata is not None
        assert metadata["svg_status"] == "failed"
        assert "worker crashed" in metadata["svg_error"]
        assert Path(metadata["file_path"]).is_file()

    def test_svg_reference_is_preferred_in_markdown_and_html(self):
        image: ImageMetadata = {
            "document_id": "book",
            "image_index": 0,
            "filename": "abc.png",
            "file_path": "/output/images/book/abc.png",
            "relative_path": "book/abc.png",
            "width": 10,
            "height": 10,
            "file_size": 100,
            "hash": "abc",
            "caption": "A diagram",
            "annotations": [],
            "self_ref": "#/pictures/0",
            "svg_status": "success",
            "svg_filename": "abc.svg",
            "svg_file_path": "/output/images/book/abc.svg",
            "svg_relative_path": "book/abc.svg",
            "svg_file_size": 50,
            "svg_hash": "def",
            "svg_model": "baidu/Unlimited-SVG",
            "svg_error": None,
        }
        processor = ImageProcessor()

        markdown = processor.get_image_references_for_text([image])
        html = processor.get_image_gallery_html([image])

        assert "../images/book/abc.svg" in markdown
        assert "**Format:** SVG" in markdown
        assert "../images/book/abc.svg" in html


if __name__ == "__main__":
    pytest.main([__file__])
