
"""
Knowly - Retrieval Service

Document-filtered semantic retrieval with metadata preservation.

AI Architecture:
    - Cloudflare BGE-M3: Text embeddings.
    - Google Gemini: Image-to-text understanding.
    - Zilliz Cloud: Vector similarity search.
    - Reranker: Combined semantic and lexical ranking.

Image retrieval:
    Query Image -> Gemini -> Text Description
    -> BGE-M3 -> Zilliz Vector Search
"""

from __future__ import annotations

import asyncio
import logging

from pathlib import Path
from typing import Any

from backend.utils.config import settings

from backend.services.multimodal_embeddings import (
    multimodal_embedding_service,
)

from backend.services.vision_service import (
    vision_service,
)

from backend.services.reranker import reranker


logger = logging.getLogger(__name__)


class RetrievalError(Exception):
    """Raised when document retrieval fails."""


class RetrievalService:
    """Perform semantic retrieval over indexed documents."""

    COLLECTION_NAME = settings.ZILLIZ_COLLECTION

    DEFAULT_TOP_K = 30
    DEFAULT_FINAL_K = 12

    def __init__(
        self,
        vector_store: Any = None,
        embedding_service: Any = None,
        reranking_service: Any = None,
        vision_service_instance: Any = None,
        collection_name: str = COLLECTION_NAME,
        top_k: int = DEFAULT_TOP_K,
        final_k: int = DEFAULT_FINAL_K,
    ) -> None:

        if top_k <= 0 or final_k <= 0:
            raise ValueError(
                "Retrieval limits must be positive."
            )

        self.vector_store = vector_store

        self.embedding_service = (
            embedding_service or multimodal_embedding_service
        )

        self.reranking_service = (
            reranking_service or reranker
        )

        self.vision_service = (
            vision_service_instance or vision_service
        )

        self.collection_name = collection_name
        self.top_k = top_k
        self.final_k = final_k

    # =====================================================
    # CONFIGURATION
    # =====================================================

    def set_vector_store(self, vector_store: Any) -> None:
        if vector_store is None:
            raise ValueError(
                "Vector store cannot be None."
            )

        self.vector_store = vector_store

    def _validate_vector_store(self) -> None:
        if self.vector_store is None:
            raise RetrievalError(
                "Vector store is not configured."
            )

        if not callable(
            getattr(self.vector_store, "search", None)
        ):
            raise RetrievalError(
                "Vector store must implement search()."
            )

    # =====================================================
    # QUERY VALIDATION
    # =====================================================

    @staticmethod
    def _validate_text_query(query: str) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

    # =====================================================
    # METADATA FILTERS
    # =====================================================

    @staticmethod
    def _build_filters(
        document_id: str | None = None,
        filename: str | None = None,
        content_type: str | None = None,
        page_number: int | None = None,
    ) -> dict[str, Any]:

        filters = {}

        if document_id:
            filters["document_id"] = document_id

        if filename:
            filters["filename"] = filename

        if content_type:
            filters["content_type"] = content_type

        if page_number is not None:
            filters["page_number"] = page_number

        return filters

    # =====================================================
    # TEXT EMBEDDINGS
    # =====================================================

    async def _generate_text_embedding(
        self,
        query: str,
    ) -> list[float]:

        try:
            embedding = await self.embedding_service.embed_text(
                query.strip()
            )

            if not isinstance(embedding, list) or not embedding:
                raise RetrievalError(
                    "Embedding service returned an empty vector."
                )

            if (
                len(embedding)
                != settings.MULTIMODAL_EMBEDDING_DIMENSION
            ):
                raise RetrievalError(
                    "Embedding dimension mismatch. "
                    f"Expected {settings.MULTIMODAL_EMBEDDING_DIMENSION}, "
                    f"received {len(embedding)}."
                )

            return embedding

        except RetrievalError:
            raise

        except Exception as exc:
            logger.exception(
                "Query embedding failed."
            )

            raise RetrievalError(
                f"Could not generate query embedding: {exc}"
            ) from exc

    # =====================================================
    # IMAGE-TO-TEXT QUERY
    # =====================================================

    async def _describe_query_image(
        self,
        image_path: str | Path,
    ) -> str:

        try:
            description = await self.vision_service.analyze_image(
                image_path=image_path,
                prompt=(
                    "Describe this image for semantic document search. "
                    "Identify its main subject, visible text, technical "
                    "terms, labels, objects, chart values, table contents, "
                    "diagram components and relationships. Preserve "
                    "readable numerical values and terminology. "
                    "Do not invent information. Return a detailed "
                    "searchable textual description."
                ),
            )

            if (
                not isinstance(description, str)
                or not description.strip()
            ):
                raise RetrievalError(
                    "Gemini returned an empty image description."
                )

            return description.strip()

        except RetrievalError:
            raise

        except Exception as exc:
            logger.exception(
                "Image description generation failed."
            )

            raise RetrievalError(
                f"Could not describe query image: {exc}"
            ) from exc

    async def _generate_image_query_embedding(
        self,
        image_path: str | Path,
    ) -> tuple[list[float], str]:

        description = await self._describe_query_image(
            image_path
        )

        embedding = await self._generate_text_embedding(
            description
        )

        return embedding, description

    # =====================================================
    # VECTOR SEARCH
    # =====================================================

    async def _vector_search(
        self,
        query_vector: list[float],
        limit: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:

        self._validate_vector_store()

        if not query_vector:
            raise RetrievalError(
                "Query embedding is empty."
            )

        try:
            results = await asyncio.to_thread(
                self.vector_store.search,
                query_vector=query_vector,
                collection_name=self.collection_name,
                limit=limit,
                filters=filters or None,
            )

            if results is None:
                return []

            if not isinstance(results, list):
                raise RetrievalError(
                    "Vector store returned an invalid result."
                )

            logger.info(
                "Vector search returned %d raw records.",
                len(results),
            )

            return results

        except RetrievalError:
            raise

        except Exception as exc:
            logger.exception(
                "Zilliz vector search failed."
            )

            raise RetrievalError(
                f"Vector search failed: {exc}"
            ) from exc

    # =====================================================
    # RESULT NORMALIZATION
    # =====================================================

    @staticmethod
    def _normalize_result(
        result: Any,
    ) -> dict[str, Any]:
        """Normalize results without losing metadata."""

        if not isinstance(result, dict):
            raise RetrievalError(
                "Vector search returned a non-dictionary record."
            )

        payload = result.get("payload") or {}

        if not isinstance(payload, dict):
            payload = {}

        result_metadata = result.get("metadata") or {}

        if not isinstance(result_metadata, dict):
            result_metadata = {}

        nested_metadata = payload.get("metadata") or {}

        if not isinstance(nested_metadata, dict):
            nested_metadata = {}

        # Preserve metadata from every supported result location.
        normalized = {
            **result_metadata,
            **nested_metadata,
            **payload,
        }

        # Prefer explicit top-level values.
        document_id = (
            result.get("document_id")
            or payload.get("document_id")
            or nested_metadata.get("document_id")
            or result_metadata.get("document_id")
            or normalized.get("document_id")
        )

        text = (
            result.get("text")
            or payload.get("text")
            or nested_metadata.get("text")
            or normalized.get("extracted_text")
            or ""
        )

        result_id = (
            result.get("id")
            or payload.get("id")
        )

        score = result.get(
            "score",
            result.get(
                "distance",
                result.get("vector_score", 0.0),
            ),
        )

        try:
            vector_score = float(score or 0.0)
        except (TypeError, ValueError):
            vector_score = 0.0

        normalized["id"] = (
            str(result_id) if result_id is not None else None
        )

        normalized["document_id"] = (
            str(document_id)
            if document_id is not None
            else None
        )

        normalized["text"] = (
            text.strip() if isinstance(text, str) else ""
        )

        normalized["vector_score"] = vector_score

        normalized["filename"] = (
            normalized.get("filename")
            or normalized.get("source")
        )

        normalized["source"] = (
            normalized.get("source")
            or normalized.get("filename")
        )

        return normalized

    # =====================================================
    # DUPLICATE REMOVAL
    # =====================================================

    @staticmethod
    def _remove_duplicates(
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Remove duplicate records without collapsing distinct chunks."""

        unique = []
        seen = set()

        for item in results:

            result_id = item.get("id")

            if result_id is not None:
                identity = ("id", str(result_id))

            else:
                identity = (
                    "content",
                    str(item.get("document_id") or ""),
                    str(item.get("filename") or ""),
                    str(item.get("page_number") or ""),
                    str(item.get("chunk_index") or ""),
                    str(item.get("text") or "").casefold(),
                )

            if identity in seen:
                continue

            seen.add(identity)
            unique.append(item)

        return unique

    # =====================================================
    # DOCUMENT FILTER SAFETY
    # =====================================================

    @staticmethod
    def _apply_document_filter(
        results: list[dict[str, Any]],
        document_id: str | None,
    ) -> list[dict[str, Any]]:
        """
        Verify document IDs when present.

        Zilliz already applies the document filter. If a returned
        record lacks document_id in its payload, preserve it rather
        than incorrectly discarding it during normalization.
        """

        if not document_id:
            return results

        requested_id = str(document_id)

        filtered = []

        for item in results:
            returned_id = item.get("document_id")

            if returned_id is None:
                logger.warning(
                    "Search result %s has no document_id in its "
                    "normalized payload. Preserving the result; "
                    "Zilliz applied the original filter.",
                    item.get("id"),
                )

                filtered.append(item)
                continue

            if str(returned_id) == requested_id:
                filtered.append(item)

        return filtered

    # =====================================================
    # RERANKING
    # =====================================================

    def _rerank_results(
        self,
        query: str,
        results: list[dict[str, Any]],
        final_k: int,
    ) -> list[dict[str, Any]]:

        text_results = [
            item
            for item in results
            if (
                isinstance(item.get("text"), str)
                and item.get("text", "").strip()
            )
        ]

        if not text_results:
            logger.warning(
                "No textual chunks available for reranking."
            )
            return []

        try:
            reranked = self.reranking_service.rerank(
                query=query,
                retrieved_chunks=text_results,
                top_k=len(text_results),
            )

            if not isinstance(reranked, list):
                raise RerankerError(
                    "Reranker returned an invalid result."
                )

        except Exception:
            logger.exception(
                "Reranking failed; using vector ranking."
            )

            reranked = text_results

        originals = {
            str(item.get("id")): item
            for item in text_results
            if item.get("id") is not None
        }

        merged = []

        for item in reranked:

            if not isinstance(item, dict):
                continue

            original = originals.get(
                str(item.get("id")),
                {},
            )

            merged.append({
                **original,
                **item,
            })

        if not merged:
            merged = text_results

        # Use combined score when provided by the reranker.
        merged.sort(
            key=lambda item: (
                float(
                    item.get(
                        "combined_score",
                        item.get("relevance_score", 0.0),
                    ) or 0.0
                ),
                float(
                    item.get("vector_score", 0.0) or 0.0
                ),
            ),
            reverse=True,
        )

        return merged[:final_k]

    # =====================================================
    # TEXT SEARCH
    # =====================================================

    async def search_text(
        self,
        query: str,
        top_k: int | None = None,
        final_k: int | None = None,
        document_id: str | None = None,
        filename: str | None = None,
        content_type: str | None = None,
        page_number: int | None = None,
    ) -> dict[str, Any]:

        self._validate_text_query(query)
        self._validate_vector_store()

        selected_top_k = (
            self.top_k if top_k is None else top_k
        )

        selected_final_k = (
            self.final_k if final_k is None else final_k
        )

        if selected_top_k <= 0 or selected_final_k <= 0:
            raise ValueError(
                "Retrieval limits must be positive."
            )

        selected_final_k = min(
            selected_final_k,
            selected_top_k,
        )

        query_vector = await self._generate_text_embedding(
            query
        )

        filters = self._build_filters(
            document_id=document_id,
            filename=filename,
            content_type=content_type,
            page_number=page_number,
        )

        raw_results = await self._vector_search(
            query_vector=query_vector,
            limit=selected_top_k,
            filters=filters,
        )

        normalized = [
            self._normalize_result(item)
            for item in raw_results
        ]

        logger.info(
            "Retrieval diagnostics: raw=%d, normalized=%d",
            len(raw_results),
            len(normalized),
        )

        # Verify IDs without dropping records that lack normalized IDs.
        document_filtered = self._apply_document_filter(
            normalized,
            document_id,
        )

        logger.info(
            "Retrieval diagnostics: after_document_filter=%d",
            len(document_filtered),
        )

        unique_results = self._remove_duplicates(
            document_filtered
        )

        logger.info(
            "Retrieval diagnostics: after_deduplication=%d",
            len(unique_results),
        )

        final_results = self._rerank_results(
            query=query,
            results=unique_results,
            final_k=selected_final_k,
        )

        logger.info(
            "Text retrieval completed. Document=%s, "
            "raw=%d, candidates=%d, final=%d",
            document_id or "all",
            len(raw_results),
            len(unique_results),
            len(final_results),
        )

        return {
            "query": query,
            "query_type": "text",
            "collection": self.collection_name,
            "document_id": document_id,
            "total_retrieved": len(raw_results),
            "total_unique": len(unique_results),
            "total_results": len(final_results),
            "results": final_results,
            "status": "success",
        }

    # =====================================================
    # IMAGE SEARCH
    # =====================================================

    async def search_image(
        self,
        image_path: str | Path,
        top_k: int | None = None,
        document_id: str | None = None,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:

        if not image_path:
            raise ValueError(
                "Image path cannot be empty."
            )

        self._validate_vector_store()

        selected_top_k = (
            self.top_k if top_k is None else top_k
        )

        if selected_top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        query_vector, image_description = (
            await self._generate_image_query_embedding(
                image_path
            )
        )

        filters = self._build_filters(
            document_id=document_id,
            filename=filename,
            content_type=content_type,
        )

        raw_results = await self._vector_search(
            query_vector=query_vector,
            limit=selected_top_k,
            filters=filters,
        )

        normalized = [
            self._normalize_result(item)
            for item in raw_results
        ]

        document_filtered = self._apply_document_filter(
            normalized,
            document_id,
        )

        results = self._remove_duplicates(
            document_filtered
        )

        return {
            "query": image_description,
            "query_type": "image",
            "collection": self.collection_name,
            "document_id": document_id,
            "total_retrieved": len(raw_results),
            "total_unique": len(results),
            "total_results": len(results[:selected_top_k]),
            "results": results[:selected_top_k],
            "status": "success",
        }

    # =====================================================
    # SERVICE STATUS
    # =====================================================

    def get_status(self) -> dict[str, Any]:

        return {
            "configured": self.vector_store is not None,
            "collection_name": self.collection_name,
            "top_k": self.top_k,
            "final_k": self.final_k,
            "embedding_provider": "Cloudflare",
            "embedding_model": getattr(
                self.embedding_service,
                "model",
                settings.MULTIMODAL_MODEL,
            ),
            "embedding_dimension": (
                settings.MULTIMODAL_EMBEDDING_DIMENSION
            ),
            "vision_provider": "Google Gemini",
            "reranking": "combined_vector_and_lexical",
        }


# =========================================================
# SHARED RETRIEVAL INSTANCE
# =========================================================

retrieval_service = RetrievalService()
