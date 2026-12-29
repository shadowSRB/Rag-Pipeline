
"""
Knowly - Chart and Graph Processor

Responsibilities:
    - Extract embedded images from PDF documents.
    - Render PDF pages to capture vector-based charts.
    - Detect duplicate visual content.
    - Save extracted visual content.
    - Preserve filename and page metadata.
    - Prepare visual metadata for Gemini processing.

Important:
    This module extracts visual content only.
    Gemini performs actual chart and image interpretation.
"""

from __future__ import annotations

import hashlib
import logging

from pathlib import Path
from typing import Any

import fitz


logger = logging.getLogger(__name__)


# =========================================================
# CHART PROCESSOR
# =========================================================

class ChartProcessor:
    """Extract and manage chart and graph visuals from PDFs."""

    def __init__(
        self,
        output_dir: str | Path = "data/extracted_images",
        render_dpi: int = 150,
        min_image_size: int = 100,
        max_rendered_pages: int | None = None,
    ) -> None:

        if render_dpi <= 0:
            raise ValueError(
                "render_dpi must be greater than zero."
            )

        if min_image_size < 0:
            raise ValueError(
                "min_image_size cannot be negative."
            )

        if (
            max_rendered_pages is not None
            and max_rendered_pages <= 0
        ):
            raise ValueError(
                "max_rendered_pages must be greater than zero."
            )

        self.output_dir = Path(output_dir)

        self.render_dpi = render_dpi

        self.min_image_size = min_image_size

        self.max_rendered_pages = max_rendered_pages

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # IMAGE HASH
    # =====================================================

    @staticmethod
    def _generate_hash(
        content: bytes,
    ) -> str:
        """Generate a SHA-256 hash for visual content."""

        return hashlib.sha256(
            content
        ).hexdigest()

    # =====================================================
    # SAVE IMAGE
    # =====================================================

    def _save_image(
        self,
        image_bytes: bytes,
        filename: str,
    ) -> Path:
        """Save image bytes to the output directory."""

        output_path = self.output_dir / filename

        output_path.write_bytes(
            image_bytes
        )

        return output_path

    # =====================================================
    # VALIDATE PDF
    # =====================================================

    @staticmethod
    def _validate_pdf(
        pdf_path: str | Path,
    ) -> Path:
        """Validate and normalize a PDF path."""

        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(
                f"PDF not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Not a valid file: {path}"
            )

        if path.suffix.lower() != ".pdf":
            raise ValueError(
                "ChartProcessor supports PDF files only."
            )

        return path

    # =====================================================
    # EXTRACT EMBEDDED PDF IMAGES
    # =====================================================

    def extract_embedded_images(
        self,
        pdf_path: str | Path,
    ) -> list[dict[str, Any]]:
        """Extract embedded images from a PDF."""

        pdf_path = self._validate_pdf(
            pdf_path
        )

        extracted: list[dict[str, Any]] = []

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

                            width = image_data.get(
                                "width",
                                0,
                            )

                            height = image_data.get(
                                "height",
                                0,
                            )

                            extension = image_data.get(
                                "ext",
                                "png",
                            )

                            if (
                                width < self.min_image_size
                                or height < self.min_image_size
                            ):
                                continue

                            content_hash = self._generate_hash(
                                image_bytes
                            )

                            # Avoid processing identical images
                            # repeatedly within this PDF.
                            if content_hash in seen_hashes:
                                continue

                            seen_hashes.add(
                                content_hash
                            )

                            filename = (
                                f"{pdf_path.stem}_page_{page_number}_"
                                f"image_{image_index}_"
                                f"{content_hash[:8]}.{extension}"
                            )

                            saved_path = self._save_image(
                                image_bytes,
                                filename,
                            )

                            extracted.append({

                                "filename": pdf_path.name,

                                "page_number": page_number,

                                "image_index": image_index,

                                "image_path": str(saved_path),

                                "width": width,

                                "height": height,

                                "content_type": "embedded_image",

                                "content_hash": content_hash,

                                "source": str(pdf_path),

                                "vision_status": "pending",

                            })

                        except Exception:

                            logger.exception(
                                "Failed to extract image from "
                                "page %s, image %s.",
                                page_number,
                                image_index,
                            )

        except Exception as exc:

            logger.exception(
                "Failed to extract PDF images: %s",
                pdf_path.name,
            )

            raise RuntimeError(
                f"Unable to extract images from {pdf_path.name}"
            ) from exc

        logger.info(
            "Extracted %d embedded images from %s.",
            len(extracted),
            pdf_path.name,
        )

        return extracted

    # =====================================================
    # RENDER PDF PAGES
    # =====================================================

    def render_pdf_pages(
        self,
        pdf_path: str | Path,
        page_numbers: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Render PDF pages as PNG images.

        Page numbers are 1-based.

        If page_numbers is None, all eligible pages
        are rendered, subject to max_rendered_pages.
        """

        pdf_path = self._validate_pdf(
            pdf_path
        )

        rendered: list[dict[str, Any]] = []

        try:

            with fitz.open(pdf_path) as document:

                total_pages = len(document)

                if page_numbers is None:

                    selected_pages = list(
                        range(1, total_pages + 1)
                    )

                else:

                    selected_pages = sorted(
                        set(page_numbers)
                    )

                if self.max_rendered_pages is not None:

                    selected_pages = selected_pages[
                        :self.max_rendered_pages
                    ]

                zoom = self.render_dpi / 72

                matrix = fitz.Matrix(
                    zoom,
                    zoom,
                )

                for page_number in selected_pages:

                    if (
                        not isinstance(page_number, int)
                        or page_number < 1
                        or page_number > total_pages
                    ):

                        logger.warning(
                            "Skipping invalid page number: %s",
                            page_number,
                        )

                        continue

                    page = document[
                        page_number - 1
                    ]

                    pixmap = page.get_pixmap(
                        matrix=matrix,
                        colorspace=fitz.csRGB,
                        alpha=False,
                    )

                    image_bytes = pixmap.tobytes(
                        "png"
                    )

                    content_hash = self._generate_hash(
                        image_bytes
                    )

                    filename = (
                        f"{pdf_path.stem}_page_{page_number}_"
                        f"render_{content_hash[:8]}.png"
                    )

                    saved_path = self._save_image(
                        image_bytes,
                        filename,
                    )

                    rendered.append({

                        "filename": pdf_path.name,

                        "page_number": page_number,

                        "image_path": str(saved_path),

                        "width": pixmap.width,

                        "height": pixmap.height,

                        "content_type": "rendered_page",

                        "content_hash": content_hash,

                        "source": str(pdf_path),

                        "vision_status": "pending",

                    })

            logger.info(
                "Rendered %d pages from %s.",
                len(rendered),
                pdf_path.name,
            )

        except Exception as exc:

            logger.exception(
                "PDF page rendering failed: %s",
                pdf_path.name,
            )

            raise RuntimeError(
                f"Unable to render PDF: {pdf_path.name}"
            ) from exc

        return rendered

    # =====================================================
    # COMPLETE PDF VISUAL PROCESSING
    # =====================================================

    def process_pdf(
        self,
        pdf_path: str | Path,
        render_all_pages: bool = True,
    ) -> dict[str, Any]:
        """
        Extract embedded images and optionally render pages.

        Embedded images and rendered pages are returned separately.
        """

        pdf_path = self._validate_pdf(
            pdf_path
        )

        logger.info(
            "Starting visual extraction: %s",
            pdf_path.name,
        )

        embedded_images = self.extract_embedded_images(
            pdf_path
        )

        rendered_pages = []

        if render_all_pages:

            rendered_pages = self.render_pdf_pages(
                pdf_path
            )

        result = {

            "filename": pdf_path.name,

            "source": str(pdf_path),

            "embedded_images": embedded_images,

            "rendered_pages": rendered_pages,

            "total_embedded_images": len(
                embedded_images
            ),

            "total_rendered_pages": len(
                rendered_pages
            ),

            "status": "success",

            "vision_interpretation": "not_performed",

        }

        logger.info(
            "Visual extraction completed for %s | "
            "Images: %d | Rendered pages: %d",
            pdf_path.name,
            len(embedded_images),
            len(rendered_pages),
        )

        return result


# =========================================================
# SHARED PROCESSOR INSTANCE
# =========================================================

chart_processor = ChartProcessor()
