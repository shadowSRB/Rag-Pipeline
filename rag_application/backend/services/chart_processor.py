
"""
Knowly - Chart and Graph Processor

Responsibilities:
- Detect chart and graph regions in PDF pages.
- Render PDF pages to capture vector-based charts.
- Extract embedded chart-like images.
- Save extracted visual content.
- Preserve source filename and page number.
- Generate metadata for downstream vision processing.

Note:
This module extracts visual content only.
Actual chart interpretation requires a configured vision model.
"""

from pathlib import Path
from typing import Any
import logging
import hashlib

import fitz


logger = logging.getLogger(__name__)


class ChartProcessor:
    """Extract and manage chart and graph visuals from PDF files."""

    def __init__(
        self,
        output_dir: str | Path = "data/extracted_images",
        render_dpi: int = 150,
        min_image_size: int = 100,
    ) -> None:

        self.output_dir = Path(output_dir)
        self.render_dpi = render_dpi
        self.min_image_size = min_image_size

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # IMAGE HASH
    # =====================================================

    @staticmethod
    def _generate_hash(content: bytes) -> str:
        """Generate a stable hash for extracted visual content."""

        return hashlib.sha256(content).hexdigest()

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
        output_path.write_bytes(image_bytes)

        return output_path

    # =====================================================
    # EXTRACT EMBEDDED PDF IMAGES
    # =====================================================

    def extract_embedded_images(
        self,
        pdf_path: str | Path,
    ) -> list[dict[str, Any]]:
        """Extract embedded images from a PDF."""

        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        extracted: list[dict[str, Any]] = []

        try:
            with fitz.open(pdf_path) as document:

                for page_index, page in enumerate(document):
                    page_number = page_index + 1

                    for image_index, image_info in enumerate(
                        page.get_images(full=True)
                    ):

                        xref = image_info[0]

                        try:
                            image_data = document.extract_image(xref)

                            image_bytes = image_data["image"]
                            width = image_data.get("width", 0)
                            height = image_data.get("height", 0)
                            extension = image_data.get("ext", "png")

                            if (
                                width < self.min_image_size
                                or height < self.min_image_size
                            ):
                                continue

                            content_hash = self._generate_hash(
                                image_bytes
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
                            })

                        except Exception:
                            logger.exception(
                                "Failed to extract image from page %s",
                                page_number,
                            )

        except Exception as exc:
            logger.exception(
                "Failed to process PDF: %s",
                pdf_path,
            )

            raise RuntimeError(
                f"Unable to extract images from {pdf_path.name}"
            ) from exc

        logger.info(
            "Extracted %d embedded images from %s",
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
        Render PDF pages as images.

        Page numbers are 1-based.

        If page_numbers is None, all pages are rendered.
        """

        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        rendered: list[dict[str, Any]] = []

        try:
            with fitz.open(pdf_path) as document:

                total_pages = len(document)

                # FIX: Generate 1-based page numbers.
                if page_numbers is None:
                    selected_pages = range(
                        1,
                        total_pages + 1,
                    )
                else:
                    selected_pages = sorted(
                        set(page_numbers)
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

                    # Convert 1-based page number to zero-based index.
                    page = document[page_number - 1]

                    zoom = self.render_dpi / 72
                    matrix = fitz.Matrix(zoom, zoom)

                    pixmap = page.get_pixmap(
                        matrix=matrix,
                        colorspace=fitz.csRGB,
                        alpha=False,
                    )

                    image_bytes = pixmap.tobytes("png")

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
                    })

            logger.info(
                "Rendered %d/%d pages from %s",
                len(rendered),
                total_pages,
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
        Extract embedded images and optionally render PDF pages.

        Embedded images and rendered pages are returned separately.
        """

        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        logger.info(
            "Starting chart and visual extraction: %s",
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
            "total_embedded_images": len(embedded_images),
            "total_rendered_pages": len(rendered_pages),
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
