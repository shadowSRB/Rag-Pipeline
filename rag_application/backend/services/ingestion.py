
from __future__ import annotations

import asyncio
import logging
import uuid

from pathlib import Path
from typing import Any

from backend.services.document_parser import DocumentParser
from backend.services.image_processor import ImageProcessor
from backend.services.chart_processor import ChartProcessor

from backend.services.multimodal_embeddings import (
    multimodal_embedding_service,
)

from backend.services.vision_service import (
    vision_service,
)

from backend.services.vector_store import (
    vector_store,
)


logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """Raised when document ingestion fails."""


class IngestionService:
    """Coordinate independent text and visual document ingestion."""

    SUPPORTED_EXTENSIONS = {
        ".pdf", ".docx", ".pptx", ".xlsx",
        ".csv", ".txt", ".md", ".markdown",
        ".jpg", ".jpeg", ".png", ".webp",
    }

    EMBEDDING_BATCH_SIZE = 4
    GEMINI_MAX_ATTEMPTS = 3

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> None:

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be non-negative "
                "and smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.document_parser = DocumentParser()
        self.image_processor = ImageProcessor()
        self.chart_processor = ChartProcessor()

    # =========================================================
    # FILE VALIDATION
    # =========================================================

    def _validate_file(self, file_path: str | Path) -> Path:

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if not path.is_file():
            raise IngestionError(
                "Provided path is not a file."
            )

        if path.stat().st_size == 0:
            raise IngestionError(
                "Uploaded document is empty."
            )

        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise IngestionError(
                f"Unsupported document format: {path.suffix}"
            )

        return path

    # =========================================================
    # TEXT CHUNKING
    # =========================================================

    def _split_text(self, text: str) -> list[str]:

        text = text.strip()

        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:

            end = min(
                start + self.chunk_size,
                text_length,
            )

            if end < text_length:

                search_start = (
                    start + int(self.chunk_size * 0.7)
                )

                boundary = max(
                    text.rfind("\n\n", search_start, end),
                    text.rfind("\n", search_start, end),
                    text.rfind(". ", search_start, end),
                )

                if boundary > search_start:
                    end = boundary + 1

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            next_start = end - self.chunk_overlap

            if next_start <= start:
                next_start = end

            start = next_start

        return chunks

    # =========================================================
    # TEXT CHUNK PREPARATION
    # =========================================================

    def _prepare_chunks(
        self,
        content_blocks: list[dict[str, Any]],
        document_id: str,
        filename: str,
    ) -> list[dict[str, Any]]:

        chunks: list[dict[str, Any]] = []

        for block_index, block in enumerate(content_blocks):

            text = block.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            text_chunks = self._split_text(text)

            for original_chunk_index, chunk_text in enumerate(
                text_chunks
            ):

                chunk_index = len(chunks)

                metadata = {
                    "filename": filename,
                    "source": filename,
                    "content_type": block.get(
                        "content_type",
                        "text",
                    ),
                    "page_number": block.get("page_number"),
                    "slide_number": block.get("slide_number"),
                    "sheet_name": block.get("sheet_name"),
                    "row_start": block.get("row_start"),
                    "row_end": block.get("row_end"),
                    "chunk_index": chunk_index,
                    "source_block_index": block_index,
                    "original_chunk_index": original_chunk_index,
                }

                chunks.append({
                    "document_id": document_id,
                    "filename": filename,
                    "content_type": metadata["content_type"],
                    "text": chunk_text,
                    "page_number": metadata["page_number"],
                    "slide_number": metadata["slide_number"],
                    "sheet_name": metadata["sheet_name"],
                    "row_start": metadata["row_start"],
                    "row_end": metadata["row_end"],
                    "chunk_index": chunk_index,
                    "source_block_index": block_index,
                    "source": filename,
                    "metadata": metadata,
                })

        return chunks

    # =========================================================
    # STANDALONE IMAGE PROCESSING
    # =========================================================

    def _process_images(
        self,
        path: Path,
    ) -> list[dict[str, Any]]:

        result = self.image_processor.process_image(path)
        result["document_id"] = None

        return [result]

    # =========================================================
    # PDF VISUAL EXTRACTION
    # =========================================================

    def _extract_pdf_visuals(
        self,
        path: Path,
    ) -> dict[str, list[dict[str, Any]]]:

        logger.info(
            "Extracting visual assets from PDF: %s",
            path.name,
        )

        embedded_images = (
            self.image_processor.extract_pdf_images(path)
        )

        rendered_pages = (
            self.chart_processor.render_pdf_pages(path)
        )

        logger.info(
            "PDF visual extraction completed: %s | "
            "Embedded images: %d | Rendered pages: %d",
            path.name,
            len(embedded_images),
            len(rendered_pages),
        )

        return {
            "embedded_images": embedded_images,
            "rendered_pages": rendered_pages,
        }

    # =========================================================
    # TEXT VECTOR INDEXING
    # =========================================================

    async def _index_text_chunks_async(
        self,
        chunks: list[dict[str, Any]],
    ) -> tuple[int, list[str]]:

        if not chunks:
            logger.info("No text chunks available.")
            return 0, []

        indexed_count = 0
        errors: list[str] = []

        for start in range(
            0,
            len(chunks),
            self.EMBEDDING_BATCH_SIZE,
        ):

            batch = chunks[
                start:start + self.EMBEDDING_BATCH_SIZE
            ]

            try:

                texts = [
                    item["text"]
                    for item in batch
                ]

                logger.info(
                    "Generating text embeddings: %d-%d of %d",
                    start + 1,
                    start + len(batch),
                    len(chunks),
                )

                embeddings = (
                    await multimodal_embedding_service.embed_text_batch(
                        texts
                    )
                )

                if len(embeddings) != len(batch):
                    raise IngestionError(
                        "Text embedding count does not match "
                        "the chunk count."
                    )

                vector_store.add_documents(
                    documents=batch,
                    embeddings=embeddings,
                    collection_name=vector_store.MULTIMODAL_COLLECTION,
                )

                indexed_count += len(batch)

                logger.info(
                    "Text vectors indexed: %d/%d",
                    indexed_count,
                    len(chunks),
                )

            except Exception as exc:

                message = (
                    f"Text batch {start + 1}-"
                    f"{start + len(batch)} failed: {exc}"
                )

                errors.append(message)

                logger.exception(message)

                # Continue with the next batch.
                continue

        return indexed_count, errors

    # =========================================================
    # GEMINI IMAGE ANALYSIS WITH RETRIES
    # =========================================================

    async def _analyze_image_with_retry(
        self,
        image_path: Path,
    ) -> str:

        prompt = (
            "You are analyzing an image for a document "
            "search and question-answering system.\n\n"
            "Describe the image accurately and in detail.\n"
            "Extract readable text, headings, labels, "
            "numbers and captions.\n"
            "If it contains a chart, describe its title, "
            "axes, legends, values and trends.\n"
            "If it contains a table, preserve its rows, "
            "columns and visible values.\n"
            "If it contains a diagram, explain its "
            "components, connections and flow.\n"
            "If it contains source code, transcribe "
            "readable code accurately.\n"
            "Do not invent unreadable information.\n"
            "Return a detailed searchable description."
        )

        last_error = None

        for attempt in range(1, self.GEMINI_MAX_ATTEMPTS + 1):

            try:

                description = await vision_service.analyze_image(
                    image_path=image_path,
                    prompt=prompt,
                )

                if not description or not description.strip():
                    raise ValueError(
                        "Gemini returned an empty description."
                    )

                return description.strip()

            except Exception as exc:

                last_error = exc

                logger.warning(
                    "Image analysis attempt %d/%d failed for %s: %s",
                    attempt,
                    self.GEMINI_MAX_ATTEMPTS,
                    image_path.name,
                    exc,
                )

                if attempt < self.GEMINI_MAX_ATTEMPTS:

                    delay = 2 ** attempt

                    logger.info(
                        "Retrying image analysis in %d seconds.",
                        delay,
                    )

                    await asyncio.sleep(delay)

        raise RuntimeError(
            f"Image analysis failed after "
            f"{self.GEMINI_MAX_ATTEMPTS} attempts: {last_error}"
        )

    # =========================================================
    # VISUAL VECTOR INDEXING
    # =========================================================

    async def _index_visual_assets_async(
        self,
        visual_assets: dict[str, list[dict[str, Any]]],
        document_id: str,
        filename: str,
    ) -> tuple[int, list[dict[str, str]]]:

        indexed_count = 0
        errors: list[dict[str, str]] = []
        processed_hashes: set[str] = set()

        all_assets = (
            visual_assets.get("embedded_images", [])
            + visual_assets.get("rendered_pages", [])
        )

        if not all_assets:
            logger.info(
                "No visual assets found for %s.",
                filename,
            )
            return 0, errors

        logger.info(
            "Starting visual indexing for %s | Assets: %d",
            filename,
            len(all_assets),
        )

        for asset_index, asset in enumerate(all_assets, start=1):

            image_path = Path(asset.get("image_path", ""))

            try:

                if not image_path.exists():
                    raise FileNotFoundError(
                        f"Extracted image not found: {image_path}"
                    )

                content_hash = asset.get("content_hash")

                if (
                    content_hash
                    and content_hash in processed_hashes
                ):
                    logger.info(
                        "Skipping duplicate visual asset: %s",
                        image_path.name,
                    )
                    continue

                logger.info(
                    "Analyzing visual asset %d/%d: %s",
                    asset_index,
                    len(all_assets),
                    image_path.name,
                )

                # STEP 1: GEMINI IMAGE UNDERSTANDING

                description = await self._analyze_image_with_retry(
                    image_path
                )

                logger.info(
                    "Gemini analysis completed: %s",
                    image_path.name,
                )

                # STEP 2: PREPARE SEARCHABLE VISUAL RECORD

                page_number = asset.get("page_number")

                visual_text = (
                    f"Visual content from document: {filename}\n"
                    f"Content type: "
                    f"{asset.get('content_type', 'image')}\n"
                    f"Page number: "
                    f"{page_number or 'Not applicable'}\n"
                    f"Image description:\n{description}"
                )

                metadata = {
                    "filename": filename,
                    "source": filename,
                    "document_id": document_id,
                    "content_type": "image",
                    "visual_type": asset.get(
                        "content_type",
                        "image",
                    ),
                    "page_number": page_number,
                    "image_path": str(image_path.resolve()),
                    "image_filename": image_path.name,
                    "content_hash": content_hash,
                    "description": description,
                    "width": asset.get("width"),
                    "height": asset.get("height"),
                }

                visual_document = {
                    "document_id": document_id,
                    "filename": filename,
                    "content_type": "image",
                    "text": visual_text,
                    "source": filename,
                    "page_number": page_number,
                    "image_path": str(image_path.resolve()),
                    "description": description,
                    "metadata": metadata,
                }

                # STEP 3: GENERATE COMBINED IMAGE-TEXT EMBEDDING

                logger.info(
                    "Generating Nemotron visual embedding: %s",
                    image_path.name,
                )

                embedding = (
                    await multimodal_embedding_service
                    .embed_multimodal_document(
                        text=visual_text,
                        image_path=image_path,
                    )
                )

                if not embedding:
                    raise ValueError(
                        "Nemotron returned an empty visual embedding."
                    )

                # STEP 4: STORE IN QDRANT

                vector_store.add_documents(
                    documents=[visual_document],
                    embeddings=[embedding],
                    collection_name=vector_store.MULTIMODAL_COLLECTION,
                )

                indexed_count += 1

                if content_hash:
                    processed_hashes.add(content_hash)

                logger.info(
                    "Visual asset indexed: %s | "
                    "Visual vectors: %d",
                    image_path.name,
                    indexed_count,
                )

            except Exception as exc:

                error_info = {
                    "image": image_path.name,
                    "error": str(exc),
                }

                errors.append(error_info)

                logger.exception(
                    "Visual asset failed: %s. "
                    "Continuing with the next asset.",
                    image_path.name,
                )

                # IMPORTANT:
                # Do not stop the document ingestion.
                # Do not delete previously indexed vectors.
                continue

        return indexed_count, errors

    # =========================================================
    # COMPLETE ASYNC INDEXING
    # =========================================================

    async def _index_all_async(
        self,
        chunks: list[dict[str, Any]],
        visual_assets: dict[str, list[dict[str, Any]]],
        document_id: str,
        filename: str,
    ) -> dict[str, Any]:

        # TEXT INDEXING IS INDEPENDENT.

        text_count, text_errors = (
            await self._index_text_chunks_async(chunks)
        )

        # VISUAL INDEXING IS INDEPENDENT.
        # A visual failure cannot roll back text vectors.

        visual_count, visual_errors = (
            await self._index_visual_assets_async(
                visual_assets=visual_assets,
                document_id=document_id,
                filename=filename,
            )
        )

        return {
            "text_count": text_count,
            "visual_count": visual_count,
            "text_errors": text_errors,
            "visual_errors": visual_errors,
        }

    # =========================================================
    # SYNC INDEXING ENTRY POINT
    # =========================================================

    def _index_document(
        self,
        chunks: list[dict[str, Any]],
        visual_assets: dict[str, list[dict[str, Any]]],
        document_id: str,
        filename: str,
    ) -> dict[str, Any]:

        """
        Run asynchronous model operations from the
        synchronous ingestion method.

        No global rollback is performed here.
        Successfully indexed vectors are preserved.
        """

        return asyncio.run(
            self._index_all_async(
                chunks=chunks,
                visual_assets=visual_assets,
                document_id=document_id,
                filename=filename,
            )
        )

    # =========================================================
    # MAIN INGESTION PIPELINE
    # =========================================================

    def ingest_document(
        self,
        file_path: str | Path,
        document_id: str | None = None,
    ) -> dict[str, Any]:

        path = self._validate_file(file_path)

        document_id = document_id or str(uuid.uuid4())
        file_type = path.suffix.lower()

        logger.info(
            "Starting ingestion: %s | ID: %s",
            path.name,
            document_id,
        )

        try:

            content_blocks: list[dict[str, Any]] = []
            total_pages = None

            visual_assets = {
                "embedded_images": [],
                "rendered_pages": [],
            }

            # STEP 1: PROCESS STANDALONE IMAGE

            if file_type in {".jpg", ".jpeg", ".png", ".webp"}:

                logger.info(
                    "Standalone image detected: %s",
                    path.name,
                )

                visual_assets["embedded_images"] = (
                    self._process_images(path)
                )

            # STEP 2: PARSE DOCUMENT TEXT

            else:

                logger.info(
                    "Parsing document text: %s",
                    path.name,
                )

                parsed_document = (
                    self.document_parser.parse_document(path)
                )

                content_blocks = parsed_document.get(
                    "content_blocks",
                    [],
                )

                total_pages = parsed_document.get("total_pages")

            # STEP 3: EXTRACT PDF VISUAL CONTENT

            if file_type == ".pdf":

                visual_assets = self._extract_pdf_visuals(path)

            # STEP 4: ATTACH DOCUMENT ID TO VISUAL ASSETS

            for asset_list in visual_assets.values():

                for asset in asset_list:
                    asset["document_id"] = document_id

            # STEP 5: PREPARE TEXT CHUNKS

            chunks = self._prepare_chunks(
                content_blocks=content_blocks,
                document_id=document_id,
                filename=path.name,
            )

            total_visual_assets = sum(
                len(items)
                for items in visual_assets.values()
            )

            logger.info(
                "Extraction completed: %s | "
                "Text blocks: %d | Text chunks: %d | "
                "Visual assets: %d",
                path.name,
                len(content_blocks),
                len(chunks),
                total_visual_assets,
            )

            # STEP 6: INDEX TEXT AND VISUAL CONTENT

            indexing_result = self._index_document(
                chunks=chunks,
                visual_assets=visual_assets,
                document_id=document_id,
                filename=path.name,
            )

            text_indexed = indexing_result["text_count"]
            visual_indexed = indexing_result["visual_count"]

            text_errors = indexing_result["text_errors"]
            visual_errors = indexing_result["visual_errors"]

            total_indexed = text_indexed + visual_indexed

            # STEP 7: DETERMINE INDEXING STATUS

            has_errors = bool(text_errors or visual_errors)

            if total_indexed == 0:

                if has_errors:
                    indexing_status = "failed"
                else:
                    indexing_status = "skipped_empty"

            elif has_errors:

                indexing_status = "partial"

            else:

                indexing_status = "completed"

            final_status = (
                "success" if total_indexed > 0 else "failed"
            )

            # STEP 8: DOCUMENT METADATA

            document_metadata = {
                "document_id": document_id,
                "filename": path.name,
                "file_type": file_type,
                "file_size": path.stat().st_size,
                "total_pages": total_pages,
                "total_content_blocks": len(content_blocks),
                "total_text_chunks": len(chunks),
                "total_text_vectors_indexed": text_indexed,
                "total_visual_vectors_indexed": visual_indexed,
                "total_indexed_chunks": total_indexed,
                "total_embedded_images": len(
                    visual_assets["embedded_images"]
                ),
                "total_rendered_pages": len(
                    visual_assets["rendered_pages"]
                ),
                "text_indexing_status": (
                    "completed"
                    if text_indexed == len(chunks) and not text_errors
                    else (
                        "partial"
                        if text_indexed > 0
                        else "failed"
                        if text_errors
                        else "skipped"
                    )
                ),
                "visual_indexing_status": (
                    "completed"
                    if visual_indexed == total_visual_assets
                    and not visual_errors
                    else (
                        "partial"
                        if visual_indexed > 0
                        else "failed"
                        if visual_errors
                        else "skipped"
                    )
                ),
            }

            logger.info(
                "Ingestion finished: %s | "
                "Text: %d | Visual: %d | Total: %d | Status: %s",
                path.name,
                text_indexed,
                visual_indexed,
                total_indexed,
                indexing_status,
            )

            return {
                "document_id": document_id,
                "filename": path.name,
                "file_type": file_type,
                "status": final_status,
                "metadata": document_metadata,
                "content_blocks": content_blocks,
                "chunks": chunks,
                "visual_assets": visual_assets,
                "indexing_status": indexing_status,
                "indexed_chunks": total_indexed,
                "indexed_text_chunks": text_indexed,
                "indexed_visual_assets": visual_indexed,
                "text_errors": text_errors,
                "visual_errors": visual_errors,
                "message": (
                    "Document indexed successfully."
                    if indexing_status == "completed"
                    else (
                        "Document partially indexed. "
                        "Successfully indexed content has been preserved."
                        if indexing_status == "partial"
                        else (
                            "Document indexing failed. "
                            "Check the indexing errors."
                            if indexing_status == "failed"
                            else "No indexable content was found."
                        )
                    )
                ),
            }

        except Exception as exc:

            logger.exception(
                "Document ingestion failed: %s",
                path.name,
            )

            # No global vector deletion here.
            # Never remove successfully indexed document content
            # because a later processing step failed.

            raise IngestionError(
                f"Failed to ingest document {path.name}: {exc}"
            ) from exc


# Shared service instance.
ingestion_service = IngestionService()
