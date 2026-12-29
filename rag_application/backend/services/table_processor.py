
"""
Knowly - Table Processor

Responsibilities:
    - Extract tables from supported document formats.
    - Normalize table rows and columns.
    - Preserve table structure.
    - Generate readable text representations.
    - Preserve document and page references.
    - Save extracted table data as JSON.
    - Prepare tables for downstream embedding and retrieval.

Supported formats:
    PDF, DOCX, PPTX, XLSX, CSV

Important:
    This module extracts and structures table data.
    It does not generate embeddings.
    It does not interpret missing numerical values.
"""

from __future__ import annotations

import csv
import json
import logging
import re

from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM EXCEPTION
# =========================================================

class TableProcessingError(Exception):
    """Raised when table processing fails."""


# =========================================================
# TABLE PROCESSOR
# =========================================================

class TableProcessor:
    """Extract and process structured document tables."""

    SUPPORTED_FORMATS = {
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".csv",
    }

    def __init__(
        self,
        output_dir: str | Path = "data/extracted_tables",
        max_rows: int = 10000,
        max_columns: int = 200,
    ) -> None:

        if max_rows <= 0:
            raise ValueError(
                "max_rows must be greater than zero."
            )

        if max_columns <= 0:
            raise ValueError(
                "max_columns must be greater than zero."
            )

        self.output_dir = Path(output_dir)

        self.max_rows = max_rows

        self.max_columns = max_columns

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # VALIDATION
    # =====================================================

    def _validate_file(
        self,
        file_path: str | Path,
    ) -> Path:
        """Validate an input document."""

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if not path.is_file():
            raise TableProcessingError(
                "Input path must point to a file."
            )

        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise TableProcessingError(
                f"Unsupported table format: {path.suffix}"
            )

        if path.stat().st_size == 0:
            raise TableProcessingError(
                "Input document is empty."
            )

        return path

    # =====================================================
    # DATA NORMALIZATION
    # =====================================================

    @staticmethod
    def _clean_value(
        value: Any,
    ) -> str:
        """Convert values into normalized strings."""

        if value is None:
            return ""

        return str(value).strip()

    def _normalize_rows(
        self,
        rows: list[Any],
    ) -> list[list[str]]:
        """Normalize and limit table rows and columns."""

        normalized = []

        for row in rows[:self.max_rows]:

            if hasattr(row, "cells"):

                values = [
                    self._clean_value(cell.text)
                    for cell in row.cells[:self.max_columns]
                ]

            else:

                values = [
                    self._clean_value(value)
                    for value in list(row)[:self.max_columns]
                ]

            if any(values):
                normalized.append(values)

        return normalized

    # =====================================================
    # TABLE TEXT CONVERSION
    # =====================================================

    @staticmethod
    def table_to_text(
        rows: list[list[str]],
    ) -> str:
        """
        Convert table structure into readable text.

        The first row is treated as the header when present.
        """

        if not rows:
            return ""

        headers = rows[0]

        lines = []

        for row_index, row in enumerate(
            rows[1:],
            start=1,
        ):

            values = []

            for column_index, value in enumerate(row):

                if column_index < len(headers):

                    header = (
                        headers[column_index]
                        or f"Column {column_index + 1}"
                    )

                else:

                    header = f"Column {column_index + 1}"

                values.append(
                    f"{header}: {value}"
                )

            if values:

                lines.append(
                    f"Row {row_index}: "
                    + "; ".join(values)
                )

        # Handle a table containing only a header row.
        if not lines and headers:

            return "Table columns: " + ", ".join(
                header or f"Column {index + 1}"
                for index, header in enumerate(headers)
            )

        return "\n".join(lines)

    # =====================================================
    # TABLE METADATA
    # =====================================================

    def _create_table_record(
        self,
        rows: list[list[str]],
        filename: str,
        table_index: int,
        content_type: str,
        page_number: int | None = None,
        slide_number: int | None = None,
        sheet_name: str | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a standardized table record."""

        headers = rows[0] if rows else []

        return {

            "document_id": document_id,

            "filename": filename,

            "table_index": table_index,

            "content_type": "table",

            "source_type": content_type,

            "page_number": page_number,

            "slide_number": slide_number,

            "sheet_name": sheet_name,

            "headers": headers,

            "rows": rows,

            "row_count": len(rows),

            "column_count": max(
                (len(row) for row in rows),
                default=0,
            ),

            "text": self.table_to_text(rows),

        }

    # =====================================================
    # PDF TABLE EXTRACTION
    # =====================================================

    def extract_pdf_tables(
        self,
        file_path: str | Path,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract tables from PDF pages using PyMuPDF."""

        import fitz

        path = self._validate_file(file_path)

        tables = []

        try:

            with fitz.open(path) as document:

                for page_index, page in enumerate(document):

                    page_number = page_index + 1

                    if not hasattr(page, "find_tables"):

                        raise TableProcessingError(
                            "PDF table extraction requires a "
                            "PyMuPDF version supporting find_tables()."
                        )

                    try:

                        detected_tables = page.find_tables()

                        for table_index, table in enumerate(
                            detected_tables.tables
                        ):

                            extracted_rows = table.extract()

                            rows = self._normalize_rows(
                                extracted_rows
                            )

                            if not rows:
                                continue

                            tables.append(
                                self._create_table_record(
                                    rows=rows,
                                    filename=path.name,
                                    table_index=table_index,
                                    content_type="pdf",
                                    page_number=page_number,
                                    document_id=document_id,
                                )
                            )

                    except Exception:

                        logger.exception(
                            "PDF table extraction failed on page %d.",
                            page_number,
                        )

        except TableProcessingError:
            raise

        except Exception as exc:

            raise TableProcessingError(
                f"Unable to extract PDF tables: {path.name}"
            ) from exc

        return tables

    # =====================================================
    # DOCX TABLE EXTRACTION
    # =====================================================

    def extract_docx_tables(
        self,
        file_path: str | Path,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract tables from Word documents."""

        from docx import Document

        path = self._validate_file(file_path)

        try:

            document = Document(path)

            tables = []

            for table_index, table in enumerate(
                document.tables
            ):

                rows = self._normalize_rows(
                    table.rows
                )

                if not rows:
                    continue

                tables.append(
                    self._create_table_record(
                        rows=rows,
                        filename=path.name,
                        table_index=table_index,
                        content_type="docx",
                        document_id=document_id,
                    )
                )

            return tables

        except Exception as exc:

            raise TableProcessingError(
                f"Unable to extract DOCX tables: {path.name}"
            ) from exc

    # =====================================================
    # PPTX TABLE EXTRACTION
    # =====================================================

    def extract_pptx_tables(
        self,
        file_path: str | Path,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract tables from PowerPoint slides."""

        from pptx import Presentation

        path = self._validate_file(file_path)

        try:

            presentation = Presentation(path)

            tables = []

            table_index = 0

            for slide_index, slide in enumerate(
                presentation.slides
            ):

                for shape in slide.shapes:

                    if not shape.has_table:
                        continue

                    rows = self._normalize_rows(
                        shape.table.rows
                    )

                    if not rows:
                        continue

                    tables.append(
                        self._create_table_record(
                            rows=rows,
                            filename=path.name,
                            table_index=table_index,
                            content_type="pptx",
                            slide_number=slide_index + 1,
                            document_id=document_id,
                        )
                    )

                    table_index += 1

            return tables

        except Exception as exc:

            raise TableProcessingError(
                f"Unable to extract PPTX tables: {path.name}"
            ) from exc

    # =====================================================
    # XLSX TABLE EXTRACTION
    # =====================================================

    def extract_xlsx_tables(
        self,
        file_path: str | Path,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract spreadsheet data in read-only mode."""

        from openpyxl import load_workbook

        path = self._validate_file(file_path)

        workbook = None

        tables = []

        try:

            workbook = load_workbook(
                filename=path,
                read_only=True,
                data_only=True,
            )

            table_index = 0

            for worksheet in workbook.worksheets:

                rows = []

                for row in worksheet.iter_rows(
                    values_only=True
                ):

                    if len(rows) >= self.max_rows:

                        logger.warning(
                            "Maximum row limit reached in sheet %s.",
                            worksheet.title,
                        )

                        break

                    normalized_row = [
                        self._clean_value(value)
                        for value in row[:self.max_columns]
                    ]

                    if any(normalized_row):
                        rows.append(normalized_row)

                if not rows:
                    continue

                tables.append(
                    self._create_table_record(
                        rows=rows,
                        filename=path.name,
                        table_index=table_index,
                        content_type="xlsx",
                        sheet_name=worksheet.title,
                        document_id=document_id,
                    )
                )

                table_index += 1

            return tables

        except Exception as exc:

            raise TableProcessingError(
                f"Unable to extract XLSX tables: {path.name}"
            ) from exc

        finally:

            if workbook is not None:
                workbook.close()

    # =====================================================
    # CSV TABLE EXTRACTION
    # =====================================================

    def extract_csv_tables(
        self,
        file_path: str | Path,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract CSV data incrementally."""

        path = self._validate_file(file_path)

        rows = []

        try:

            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:

                reader = csv.reader(file)

                for row in reader:

                    if len(rows) >= self.max_rows:

                        logger.warning(
                            "CSV row limit reached: %s",
                            path.name,
                        )

                        break

                    normalized_row = [
                        self._clean_value(value)
                        for value in row[:self.max_columns]
                    ]

                    if any(normalized_row):
                        rows.append(normalized_row)

            if not rows:
                return []

            return [
                self._create_table_record(
                    rows=rows,
                    filename=path.name,
                    table_index=0,
                    content_type="csv",
                    document_id=document_id,
                )
            ]

        except UnicodeDecodeError as exc:

            raise TableProcessingError(
                f"Unable to decode CSV: {path.name}"
            ) from exc

        except OSError as exc:

            raise TableProcessingError(
                f"Unable to read CSV: {path.name}"
            ) from exc

    # =====================================================
    # JSON OUTPUT
    # =====================================================

    def _get_output_path(
        self,
        path: Path,
        document_id: str | None,
    ) -> Path:
        """Generate a collision-resistant JSON output filename."""

        if document_id:

            safe_document_id = re.sub(
                r"[^a-zA-Z0-9_-]",
                "_",
                str(document_id),
            )

            suffix = safe_document_id[:80]

        else:

            suffix = "tables"

        return self.output_dir / (
            f"{path.stem}_{suffix}_tables.json"
        )

    # =====================================================
    # MAIN PROCESSOR
    # =====================================================

    def process_document(
        self,
        file_path: str | Path,
        document_id: str | None = None,
        save_json: bool = True,
    ) -> dict[str, Any]:
        """Automatically extract tables based on file type."""

        path = self._validate_file(file_path)

        extension = path.suffix.lower()

        extractors = {

            ".pdf": self.extract_pdf_tables,

            ".docx": self.extract_docx_tables,

            ".pptx": self.extract_pptx_tables,

            ".xlsx": self.extract_xlsx_tables,

            ".csv": self.extract_csv_tables,

        }

        try:

            tables = extractors[extension](
                path,
                document_id=document_id,
            )

            output_path = None

            if save_json and tables:

                output_path = self._get_output_path(
                    path,
                    document_id,
                )

                with output_path.open(
                    "w",
                    encoding="utf-8",
                ) as file:

                    json.dump(
                        tables,
                        file,
                        indent=2,
                        ensure_ascii=False,
                    )

            logger.info(
                "Processed %d tables from %s.",
                len(tables),
                path.name,
            )

            return {

                "filename": path.name,

                "document_id": document_id,

                "total_tables": len(tables),

                "tables": tables,

                "output_path": (
                    str(output_path)
                    if output_path
                    else None
                ),

                "status": "success",

            }

        except Exception as exc:

            logger.exception(
                "Table processing failed: %s",
                path.name,
            )

            raise TableProcessingError(
                f"Failed to process tables from "
                f"{path.name}: {exc}"
            ) from exc


# =========================================================
# SHARED TABLE PROCESSOR INSTANCE
# =========================================================

table_processor = TableProcessor()
