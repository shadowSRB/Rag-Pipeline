
"""
Knowly - Document Parser

Responsibilities:
- Detect document file types.
- Extract PDF text page by page.
- Extract DOCX paragraphs and tables.
- Extract PPTX slide text and tables.
- Extract XLSX worksheet data.
- Extract CSV records.
- Extract TXT and Markdown content.
- Preserve source metadata and location references.
- Return standardized parsing results.

Image extraction, OCR, chart processing and advanced table
processing are handled by their respective service modules.
"""

from pathlib import Path
from typing import Any
import csv
import logging

logger = logging.getLogger(__name__)


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".csv",
    ".txt",
    ".md",
    ".markdown",
}


class DocumentParser:
    """Parse supported documents into standardized content."""

    def __init__(
        self,
        max_rows: int = 10000,
        max_columns: int = 200,
        batch_size: int = 500,
    ) -> None:
        self.max_rows = max_rows
        self.max_columns = max_columns
        self.batch_size = batch_size

    @staticmethod
    def detect_file_type(file_path: str | Path) -> str:
        """Identify a document using its file extension."""

        path = Path(file_path)
        extension = path.suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

        return extension

    def parse_document(
        self,
        file_path: str | Path,
    ) -> dict[str, Any]:
        """
        Main document parsing entry point.

        Returns a standardized dictionary containing:
        - filename
        - file_type
        - total_pages
        - content_blocks
        - metadata
        - status
        """

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Expected a file, received: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Document is empty: {path.name}"
            )

        file_type = self.detect_file_type(path)

        logger.info("Parsing document: %s", path.name)

        parsers = {
            ".pdf": self._parse_pdf,
            ".docx": self._parse_docx,
            ".pptx": self._parse_pptx,
            ".xlsx": self._parse_xlsx,
            ".csv": self._parse_csv,
            ".txt": self._parse_text,
            ".md": self._parse_text,
            ".markdown": self._parse_text,
        }

        try:
            result = parsers[file_type](path)

            content_blocks = result.get("content_blocks", [])

            if not content_blocks:
                raise ValueError(
                    f"No extractable content found in {path.name}"
                )

            return {
                "filename": path.name,
                "file_type": file_type,
                "file_size": path.stat().st_size,
                "total_pages": result.get("total_pages"),
                "content_blocks": content_blocks,
                "metadata": {
                    "source": str(path),
                    "filename": path.name,
                    "file_type": file_type,
                },
                "status": "success",
            }

        except Exception:
            logger.exception(
                "Document parsing failed: %s",
                path.name,
            )
            raise

    # ---------------------------------------------------------
    # PDF PARSING
    # ---------------------------------------------------------

    def _parse_pdf(self, path: Path) -> dict[str, Any]:
        """Extract text page by page from PDF documents."""

        import fitz

        content_blocks = []

        try:
            with fitz.open(path) as document:

                for page_index, page in enumerate(document):
                    page_number = page_index + 1

                    text = page.get_text("text").strip()

                    if text:
                        content_blocks.append({
                            "content_type": "text",
                            "text": text,
                            "page_number": page_number,
                            "source": path.name,
                        })

                    # Extract tables when supported by the
                    # installed PyMuPDF version.
                    if hasattr(page, "find_tables"):
                        try:
                            tables = page.find_tables()

                            for table_index, table in enumerate(
                                tables.tables
                            ):
                                rows = table.extract()

                                if rows:
                                    content_blocks.append({
                                        "content_type": "table",
                                        "text": self._table_to_text(rows),
                                        "data": rows,
                                        "table_index": table_index,
                                        "page_number": page_number,
                                        "source": path.name,
                                    })

                        except Exception:
                            logger.warning(
                                "Table extraction failed on PDF page %s",
                                page_number,
                            )

                total_pages = len(document)

        except Exception as exc:
            raise RuntimeError(
                f"Unable to read PDF: {path.name}"
            ) from exc

        return {
            "total_pages": total_pages,
            "content_blocks": content_blocks,
        }

    # ---------------------------------------------------------
    # DOCX PARSING
    # ---------------------------------------------------------

    def _parse_docx(self, path: Path) -> dict[str, Any]:
        """Extract paragraphs and tables from DOCX documents."""

        from docx import Document

        document = Document(path)
        content_blocks = []

        # Preserve the original order of paragraphs and tables.
        from docx.text.paragraph import Paragraph
        from docx.table import Table

        for element in document.element.body.iterchildren():

            if element.tag.endswith("}p"):
                paragraph = Paragraph(element, document)

                text = paragraph.text.strip()

                if text:
                    content_blocks.append({
                        "content_type": "text",
                        "text": text,
                        "source": path.name,
                        "page_number": None,
                    })

            elif element.tag.endswith("}tbl"):
                table = Table(element, document)

                rows = [
                    [cell.text.strip() for cell in row.cells]
                    for row in table.rows
                ]

                if rows:
                    content_blocks.append({
                        "content_type": "table",
                        "text": self._table_to_text(rows),
                        "data": rows,
                        "source": path.name,
                        "page_number": None,
                    })

        return {
            "total_pages": None,
            "content_blocks": content_blocks,
        }

    # ---------------------------------------------------------
    # PPTX PARSING
    # ---------------------------------------------------------

    def _parse_pptx(self, path: Path) -> dict[str, Any]:
        """Extract text and tables from PowerPoint slides."""

        from pptx import Presentation

        presentation = Presentation(path)
        content_blocks = []

        for slide_index, slide in enumerate(presentation.slides):
            slide_number = slide_index + 1

            for shape in slide.shapes:

                if shape.has_text_frame:
                    text = shape.text.strip()

                    if text:
                        content_blocks.append({
                            "content_type": "text",
                            "text": text,
                            "slide_number": slide_number,
                            "source": path.name,
                        })

                if shape.has_table:
                    rows = [
                        [
                            cell.text.strip()
                            for cell in row.cells
                        ]
                        for row in shape.table.rows
                    ]

                    if rows:
                        content_blocks.append({
                            "content_type": "table",
                            "text": self._table_to_text(rows),
                            "data": rows,
                            "slide_number": slide_number,
                            "source": path.name,
                        })

        return {
            "total_pages": len(presentation.slides),
            "content_blocks": content_blocks,
        }

    # ---------------------------------------------------------
    # XLSX PARSING
    # ---------------------------------------------------------

    def _parse_xlsx(self, path: Path) -> dict[str, Any]:
        """Extract worksheet data using read-only mode."""

        from openpyxl import load_workbook

        workbook = load_workbook(
            filename=path,
            read_only=True,
            data_only=True,
        )

        content_blocks = []

        try:
            for worksheet in workbook.worksheets:

                batch = []
                row_start = 1

                for row_number, row in enumerate(
                    worksheet.iter_rows(values_only=True),
                    start=1,
                ):
                    if row_number > self.max_rows:
                        logger.warning(
                            "Maximum row limit reached in sheet %s",
                            worksheet.title,
                        )
                        break

                    values = [
                        self._clean_value(value)
                        for value in row[:self.max_columns]
                    ]

                    if not any(value != "" for value in values):
                        continue

                    batch.append(values)

                    if len(batch) >= self.batch_size:
                        content_blocks.append(
                            self._create_spreadsheet_block(
                                worksheet.title,
                                batch,
                                row_start,
                                path.name,
                            )
                        )

                        row_start = row_number + 1
                        batch = []

                if batch:
                    content_blocks.append(
                        self._create_spreadsheet_block(
                            worksheet.title,
                            batch,
                            row_start,
                            path.name,
                        )
                    )

        finally:
            workbook.close()

        return {
            "total_pages": None,
            "content_blocks": content_blocks,
        }

    # ---------------------------------------------------------
    # CSV PARSING
    # ---------------------------------------------------------

    def _parse_csv(self, path: Path) -> dict[str, Any]:
        """Read CSV records incrementally."""

        content_blocks = []

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:

                reader = csv.reader(file)

                batch = []
                row_start = 1

                for row_number, row in enumerate(reader, start=1):

                    if row_number > self.max_rows:
                        logger.warning(
                            "Maximum CSV row limit reached: %s",
                            path.name,
                        )
                        break

                    row = [
                        value.strip()
                        for value in row[:self.max_columns]
                    ]

                    if not any(row):
                        continue

                    batch.append(row)

                    if len(batch) >= self.batch_size:
                        content_blocks.append(
                            self._create_spreadsheet_block(
                                "CSV",
                                batch,
                                row_start,
                                path.name,
                            )
                        )

                        row_start = row_number + 1
                        batch = []

                if batch:
                    content_blocks.append(
                        self._create_spreadsheet_block(
                            "CSV",
                            batch,
                            row_start,
                            path.name,
                        )
                    )

        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unable to decode CSV file: {path.name}"
            ) from exc

        return {
            "total_pages": None,
            "content_blocks": content_blocks,
        }

    # ---------------------------------------------------------
    # TXT AND MARKDOWN PARSING
    # ---------------------------------------------------------

    def _parse_text(self, path: Path) -> dict[str, Any]:
        """Extract plain text and Markdown content."""

        content_blocks = []

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
            ) as file:

                chunk_index = 0

                while True:
                    text = file.read(10000)

                    if not text:
                        break

                    if text.strip():
                        content_blocks.append({
                            "content_type": "text",
                            "text": text,
                            "chunk_index": chunk_index,
                            "source": path.name,
                        })

                    chunk_index += 1

        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unable to decode text file: {path.name}"
            ) from exc

        return {
            "total_pages": None,
            "content_blocks": content_blocks,
        }

    # ---------------------------------------------------------
    # SHARED UTILITIES
    # ---------------------------------------------------------

    @staticmethod
    def _clean_value(value: Any) -> str:
        """Convert spreadsheet values into readable strings."""

        if value is None:
            return ""

        return str(value).strip()

    @staticmethod
    def _table_to_text(rows: list[list[Any]]) -> str:
        """Convert table rows into readable text."""

        lines = []

        for row in rows:
            cleaned_row = [
                str(value).strip() if value is not None else ""
                for value in row
            ]

            lines.append(" | ".join(cleaned_row))

        return "\n".join(lines)

    def _create_spreadsheet_block(
        self,
        sheet_name: str,
        rows: list[list[str]],
        row_start: int,
        filename: str,
    ) -> dict[str, Any]:
        """Create a standardized spreadsheet content block."""

        return {
            "content_type": "table",
            "text": self._table_to_text(rows),
            "data": rows,
            "sheet_name": sheet_name,
            "row_start": row_start,
            "row_end": row_start + len(rows) - 1,
            "source": filename,
        }
