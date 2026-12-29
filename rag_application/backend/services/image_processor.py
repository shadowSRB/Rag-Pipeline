
"""
Knowly - Image Processor

Responsibilities:
    - Validate uploaded images.
    - Process JPG, JPEG, PNG and WEBP files.
    - Resize large images while preserving aspect ratio.
    - Extract embedded images from PDFs when requested.
    - Save processed images for Gemini vision analysis.
    - Preserve dimensions, page numbers and source metadata.
    - Generate SHA-256 hashes for duplicate detection.

Architecture:
    ImageProcessor prepares images.
    Gemini performs image understanding.
    Cloudflare BGE-M3 embeds textual descriptions.

Important:
    BGE-M3 does not generate image embeddings.
"""

from __future__ import annotations

import hashlib
import io
import logging

from pathlib import Path
from typing import Any

import fitz

from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError,
)


logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM EXCEPTION
# =========================================================

class ImageProcessingError(Exception):
    """Raised when image processing fails."""


# =========================================================
# IMAGE PROCESSOR
# =========================================================

class ImageProcessor:
    """Process and manage images for Knowly."""

    SUPPORTED_FORMATS = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
    }

    SUPPORTED_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    def __init__(
        self,
        output_dir: str | Path = "data/extracted_images",
        max_dimension: int = 1600,
        max_file_size: int = 20 * 1024 * 1024,
    ) -> None:

        if max_dimension <= 0:
            raise ValueError(
                "max_dimension must be greater than zero."
            )

        if max_file_size <= 0:
            raise ValueError(
                "max_file_size must be greater than zero."
            )

        self.output_dir = Path(output_dir)

        self.max_dimension = max_dimension

        self.max_file_size = max_file_size

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # VALIDATION
    # =====================================================

    def _validate_file(
        self,
        image_path: Path,
    ) -> None:
        """Validate an uploaded image file."""

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if not image_path.is_file():
            raise ImageProcessingError(
                "Provided path is not a file."
            )

        if image_path.stat().st_size == 0:
            raise ImageProcessingError(
                "Image file is empty."
            )

        if image_path.stat().st_size > self.max_file_size:
            raise ImageProcessingError(
                "Image exceeds the maximum allowed file size."
            )

        if image_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ImageProcessingError(
                f"Unsupported image extension: {image_path.suffix}"
            )

    # =====================================================
    # HASH
    # =====================================================

    @staticmethod
    def _calculate_hash(
        image_bytes: bytes,
    ) -> str:
        """Generate a SHA-256 hash."""

        return hashlib.sha256(
            image_bytes
        ).hexdigest()

    # =====================================================
    # METADATA
    # =====================================================

    @staticmethod
    def _extract_metadata(
        image: Image.Image,
    ) -> dict[str, Any]:
        """Extract image dimensions and format."""

        return {
            "width": image.width,
            "height": image.height,
            "format": image.format,
            "mode": image.mode,
            "aspect_ratio": (
                round(image.width / image.height, 4)
                if image.height
                else None
            ),
        }

    # =====================================================
    # IMAGE RESIZING
    # =====================================================

    def _resize_image(
        self,
        image: Image.Image,
    ) -> Image.Image:
        """Resize an image while preserving aspect ratio."""

        image = ImageOps.exif_transpose(image)

        if max(image.size) > self.max_dimension:

            image.thumbnail(
                (
                    self.max_dimension,
                    self.max_dimension,
                ),
                Image.Resampling.LANCZOS,
            )

        return image

    # =====================================================
    # IMAGE SAVING
    # =====================================================

    def _save_image(
        self,
        image: Image.Image,
        filename: str,
        image_format: str,
    ) -> Path:
        """Save an image using its supported format."""

        output_path = self.output_dir / filename

        save_options: dict[str, Any] = {}

        if image_format == "JPEG":

            image = image.convert("RGB")

            save_options.update({
                "quality": 90,
                "optimize": True,
            })

        elif image_format == "PNG":

            save_options["optimize"] = True

        elif image_format == "WEBP":

            if image.mode not in {"RGB", "RGBA"}:
                image = image.convert("RGB")

            save_options.update({
                "quality": 90,
                "method": 4,
            })

        else:

            raise ImageProcessingError(
                f"Unsupported image format: {image_format}"
            )

        image.save(
            output_path,
            format=image_format,
            **save_options,
        )

        return output_path

    # =====================================================
    # IMAGE BYTE CONVERSION
    # =====================================================

    @staticmethod
    def _to_image_bytes(
        image: Image.Image,
        image_format: str,
    ) -> bytes:
        """Convert an image into bytes."""

        buffer = io.BytesIO()

        if image_format == "JPEG":

            image.convert("RGB").save(
                buffer,
                format="JPEG",
                quality=90,
                optimize=True,
            )

        elif image_format == "PNG":

            image.save(
                buffer,
                format="PNG",
                optimize=True,
            )

        elif image_format == "WEBP":

            if image.mode not in {"RGB", "RGBA"}:
                image = image.convert("RGB")

            image.save(
                buffer,
                format="WEBP",
                quality=90,
            )

        else:

            raise ImageProcessingError(
                f"Unsupported image format: {image_format}"
            )

        return buffer.getvalue()

    # =====================================================
    # PROCESS UPLOADED IMAGE
    # =====================================================

    def process_image(
        self,
        image_path: str | Path,
    ) -> dict[str, Any]:
        """
        Process an uploaded JPG, PNG or WEBP image.

        Returns processed image path and metadata.
        """

        image_path = Path(image_path)

        self._validate_file(image_path)

        try:

            with Image.open(image_path) as source_image:

                if source_image.format not in self.SUPPORTED_FORMATS:

                    raise ImageProcessingError(
                        f"Unsupported actual image format: "
                        f"{source_image.format}"
                    )

                source_image.load()

                original_metadata = self._extract_metadata(
                    source_image
                )

                image_format = source_image.format

                image = self._resize_image(
                    source_image.copy()
                )

                processed_bytes = self._to_image_bytes(
                    image,
                    image_format,
                )

                content_hash = self._calculate_hash(
                    processed_bytes
                )

                extension = self.SUPPORTED_FORMATS[
                    image_format
                ]

                filename = (
                    f"{image_path.stem}_"
                    f"{content_hash[:12]}{extension}"
                )

                saved_path = self._save_image(
                    image,
                    filename,
                    image_format,
                )

                processed_metadata = self._extract_metadata(
                    image
                )

                result = {

                    "filename": image_path.name,

                    "image_path": str(
                        saved_path.resolve()
                    ),

                    "original_width": original_metadata["width"],

                    "original_height": original_metadata["height"],

                    "width": processed_metadata["width"],

                    "height": processed_metadata["height"],

                    "format": image_format,

                    "content_type": "image",

                    "content_hash": content_hash,

                    "file_size": saved_path.stat().st_size,

                    "source": str(
                        image_path.resolve()
                    ),

                    "status": "success",

                    "vision_status": "pending",

                }

                logger.info(
                    "Image processed: %s | %dx%d | %s",
                    image_path.name,
                    image.width,
                    image.height,
                    image_format,
                )

                return result

        except ImageProcessingError:
            raise

        except UnidentifiedImageError as exc:

            raise ImageProcessingError(
                f"Invalid or unsupported image: {image_path.name}"
            ) from exc

        except OSError as exc:

            raise ImageProcessingError(
                f"Unable to process image: {image_path.name}"
            ) from exc

        except Exception as exc:

            logger.exception(
                "Image processing failed: %s",
                image_path.name,
            )

            raise ImageProcessingError(
                f"Image processing failed: {exc}"
            ) from exc

    # =====================================================
    # EXTRACT IMAGES FROM PDF
    # =====================================================

    def extract_pdf_images(
        self,
        pdf_path: str | Path,
    ) -> list[dict[str, Any]]:
        """
        Extract embedded images from a PDF.

        This method is retained for backward compatibility.
        ChartProcessor is the primary PDF visual extraction
        service in the Knowly ingestion pipeline.
        """

        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        if not pdf_path.is_file():
            raise ImageProcessingError(
                "Provided PDF path is not a file."
            )

        if pdf_path.suffix.lower() != ".pdf":
            raise ImageProcessingError(
                "Only PDF files can be processed."
            )

        extracted_images: list[dict[str, Any]] = []

        seen_hashes = set()

        try:

            with fitz.open(pdf_path) as document:

                for page_index, page in enumerate(document):

                    page_number = page_index + 1

                    for image_index, image_info in enumerate(
                        page.get_images(full=True)
                    ):

                        xref = image_info[0]

                        try:

                            image_data = document.extract_image(
                                xref
                            )

                            image_bytes = image_data["image"]

                            with Image.open(
                                io.BytesIO(image_bytes)
                            ) as source_image:

                                if source_image.format not in self.SUPPORTED_FORMATS:

                                    logger.info(
                                        "Skipping unsupported embedded "
                                        "image format on page %d.",
                                        page_number,
                                    )

                                    continue

                                source_image.load()

                                image_format = source_image.format

                                image = self._resize_image(
                                    source_image.copy()
                                )

                                processed_bytes = self._to_image_bytes(
                                    image,
                                    image_format,
                                )

                                content_hash = self._calculate_hash(
                                    processed_bytes
                                )

                                if content_hash in seen_hashes:
                                    continue

                                seen_hashes.add(
                                    content_hash
                                )

                                extension = self.SUPPORTED_FORMATS[
                                    image_format
                                ]

                                filename = (
                                    f"{pdf_path.stem}_page_{page_number}_"
                                    f"image_{image_index}_"
                                    f"{content_hash[:8]}{extension}"
                                )

                                saved_path = self._save_image(
                                    image,
                                    filename,
                                    image_format,
                                )

                                extracted_images.append({

                                    "filename": pdf_path.name,

                                    "image_path": str(
                                        saved_path.resolve()
                                    ),

                                    "page_number": page_number,

                                    "image_index": image_index,

                                    "width": image.width,

                                    "height": image.height,

                                    "format": image_format,

                                    "content_type": "embedded_image",

                                    "content_hash": content_hash,

                                    "source": str(
                                        pdf_path.resolve()
                                    ),

                                    "status": "success",

                                    "vision_status": "pending",

                                })

                        except Exception:

                            logger.exception(
                                "Failed to extract image from PDF "
                                "%s, page %d, image %d.",
                                pdf_path.name,
                                page_number,
                                image_index,
                            )

        except Exception as exc:

            logger.exception(
                "PDF image extraction failed: %s",
                pdf_path.name,
            )

            raise ImageProcessingError(
                f"Unable to extract images from "
                f"{pdf_path.name}: {exc}"
            ) from exc

        logger.info(
            "Extracted %d images from %s.",
            len(extracted_images),
            pdf_path.name,
        )

        return extracted_images

    # =====================================================
    # BATCH IMAGE PROCESSING
    # =====================================================

    def process_batch(
        self,
        image_paths: list[str | Path],
    ) -> dict[str, Any]:
        """Process multiple uploaded images."""

        results = []

        errors = []

        for image_path in image_paths:

            try:

                result = self.process_image(
                    image_path
                )

                results.append(result)

            except Exception as exc:

                errors.append({

                    "filename": Path(image_path).name,

                    "error": str(exc),

                })

                logger.error(
                    "Failed to process image %s: %s",
                    image_path,
                    exc,
                )

        if not errors:
            status = "success"

        elif results:
            status = "partial_success"

        else:
            status = "failed"

        return {

            "processed": results,

            "errors": errors,

            "total_processed": len(results),

            "total_failed": len(errors),

            "status": status,

        }


# =========================================================
# SHARED SERVICE INSTANCE
# =========================================================

image_processor = ImageProcessor()
