
"""
Knowly - Image Extraction Tests

Tests:
- Standalone PNG processing.
- Standalone JPEG processing.
- Image dimensions and metadata.
- Image resizing.
- PDF embedded image extraction.
- Invalid image handling.

Uses temporary test files.
Does not require uploaded documents.
"""

import io
import tempfile
import unittest

from pathlib import Path

import fitz

from PIL import Image

from backend.services.image_processor import (
    ImageProcessor,
    ImageProcessingError,
)


class TestImageExtraction(unittest.TestCase):
    """Automated tests for Knowly image processing."""

    def setUp(self):
        """Create temporary test environment."""

        self.temp_dir = tempfile.TemporaryDirectory()

        self.base_dir = Path(self.temp_dir.name)

        self.output_dir = self.base_dir / "extracted_images"

        self.output_dir.mkdir(parents=True)

        self.processor = ImageProcessor(
            output_dir=self.output_dir,
            max_dimension=800,
        )

    def tearDown(self):
        """Clean temporary test files."""

        self.temp_dir.cleanup()

    # ---------------------------------------------------------
    # TEST IMAGE CREATION
    # ---------------------------------------------------------

    def create_test_image(
        self,
        filename: str,
        image_format: str = "PNG",
        size: tuple[int, int] = (1200, 900),
    ) -> Path:
        """Create a temporary test image."""

        image_path = self.base_dir / filename

        image = Image.new(
            "RGB",
            size,
            color=(100, 150, 200),
        )

        image.save(
            image_path,
            format=image_format,
        )

        return image_path

    # ---------------------------------------------------------
    # PNG TEST
    # ---------------------------------------------------------

    def test_png_processing(self):
        """Test PNG image processing."""

        image_path = self.create_test_image(
            "test_image.png",
            "PNG",
        )

        result = self.processor.process_image(
            image_path
        )

        self.assertEqual(
            result["status"],
            "success",
        )

        self.assertEqual(
            result["format"],
            "PNG",
        )

        self.assertTrue(
            Path(result["image_path"]).exists()
        )

        self.assertGreater(
            result["width"],
            0,
        )

        print("PASS: PNG processing")

    # ---------------------------------------------------------
    # JPEG TEST
    # ---------------------------------------------------------

    def test_jpeg_processing(self):
        """Test JPEG image processing."""

        image_path = self.create_test_image(
            "test_image.jpg",
            "JPEG",
        )

        result = self.processor.process_image(
            image_path
        )

        self.assertEqual(
            result["status"],
            "success",
        )

        self.assertEqual(
            result["format"],
            "JPEG",
        )

        self.assertTrue(
            Path(result["image_path"]).exists()
        )

        print("PASS: JPEG processing")

    # ---------------------------------------------------------
    # IMAGE RESIZING TEST
    # ---------------------------------------------------------

    def test_image_resizing(self):
        """Verify large images are resized."""

        image_path = self.create_test_image(
            "large_image.png",
            "PNG",
            (2400, 1800),
        )

        result = self.processor.process_image(
            image_path
        )

        self.assertLessEqual(
            max(result["width"], result["height"]),
            800,
        )

        self.assertEqual(
            result["original_width"],
            2400,
        )

        print("PASS: Image resizing")

    # ---------------------------------------------------------
    # IMAGE METADATA TEST
    # ---------------------------------------------------------

    def test_image_metadata(self):
        """Verify image metadata is preserved."""

        image_path = self.create_test_image(
            "metadata_image.png",
        )

        result = self.processor.process_image(
            image_path
        )

        self.assertIn("filename", result)
        self.assertIn("width", result)
        self.assertIn("height", result)
        self.assertIn("content_hash", result)

        self.assertEqual(
            result["filename"],
            "metadata_image.png",
        )

        self.assertEqual(
            len(result["content_hash"]),
            64,
        )

        print("PASS: Image metadata")

    # ---------------------------------------------------------
    # PDF IMAGE EXTRACTION TEST
    # ---------------------------------------------------------

    def test_pdf_image_extraction(self):
        """Test extraction of embedded PDF images."""

        image_path = self.create_test_image(
            "pdf_source.png",
            "PNG",
            (600, 400),
        )

        pdf_path = self.base_dir / "test_document.pdf"

        # Create a PDF containing an embedded image.
        document = fitz.open()

        page = document.new_page(
            width=600,
            height=800,
        )

        page.insert_image(
            fitz.Rect(50, 50, 550, 450),
            filename=str(image_path),
        )

        document.save(pdf_path)
        document.close()

        results = self.processor.extract_pdf_images(
            pdf_path
        )

        self.assertGreaterEqual(
            len(results),
            1,
        )

        extracted = results[0]

        self.assertEqual(
            extracted["page_number"],
            1,
        )

        self.assertEqual(
            extracted["filename"],
            "test_document.pdf",
        )

        self.assertTrue(
            Path(extracted["image_path"]).exists()
        )

        print("PASS: PDF embedded image extraction")

    # ---------------------------------------------------------
    # INVALID IMAGE TEST
    # ---------------------------------------------------------

    def test_invalid_image(self):
        """Verify unsupported image files are rejected."""

        invalid_path = self.base_dir / "invalid.gif"

        Image.new(
            "RGB",
            (100, 100),
        ).save(
            invalid_path,
            format="GIF",
        )

        with self.assertRaises(ImageProcessingError):
            self.processor.process_image(
                invalid_path
            )

        print("PASS: Invalid image rejection")

    # ---------------------------------------------------------
    # MISSING IMAGE TEST
    # ---------------------------------------------------------

    def test_missing_image(self):
        """Verify missing image files are rejected."""

        missing_path = self.base_dir / "missing.png"

        with self.assertRaises(FileNotFoundError):
            self.processor.process_image(
                missing_path
            )

        print("PASS: Missing image rejection")


if __name__ == "__main__":

    print("\nKnowly - Image Extraction Test Suite\n")

    unittest.main(verbosity=2)
