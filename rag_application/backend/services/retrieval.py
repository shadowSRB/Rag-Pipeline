"""
Knowly - Retrieval Service
Document-filtered semantic retrieval with metadata preservation.
"""

import asyncio
import logging
from typing import Any

from backend.services.multimodal_embeddings import (
    multimodal_embedding_service,
)
from backend.services.reranker import reranker

logger = logging.getLogger(__name__)


class RetrievalError(Exception):
    """Raised when document retrieval fails."""


class RetrievalService:
    COLLECTION_NAME = "knowly_multimodal_v1"

    DEFAULT_TOP_K = 30
    DEFAULT_FINAL_K = 12

    def __init__(
        self,
        vector_store: Any = None,
        embedding_service: Any = None,
        reranking_service: Any = None,
        collection_name: str = COLLECTION_NAME,
        top_k: int = DEFAULT_TOP_K,
        final_k: int = DEFAULT_FINAL_K,
    ):
        if top_k <= 0 or final_k <= 0:
            raise ValueError("Retrieval limits must be positive.")

        self.vector_store = vector_store
        self.embedding_service = (
            embedding_service or multimodal_embedding_service
        )
        self.reranking_service = reranking_service or reranker
        self.collection_name = collection_name
        self.top_k = top_k
        self.final_k = final_k

    def set_vector_store(self, vector_store: Any) -> None:
        if vector_store is None:
            raise ValueError("Vector store cannot be None.")

        self.vector_store = vector_store

    def _validate_vector_store(self) -> None:
        if self.vector_store is None:
            raise RetrievalError("Vector store is not configured.")

        if not callable(getattr(self.vector_store, "search", None)):
            raise RetrievalError("Vector store must implement search().")

    @staticmethod
    def _validate_text_query(query: str) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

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

    async def _generate_text_embedding(self, query: str) -> list[float]:
        try:
            return await self.embedding_service.embed_text(query.strip())
        except Exception as exc:
            logger.exception("Query embedding failed.")
            raise RetrievalError(
                f"Could not generate query embedding: {exc}"
            ) from exc

    async def _generate_image_embedding(
        self,
        image_path: str,
    ) -> list[float]:
        try:
            return await self.embedding_service.embed_image(image_path)
        except Exception as exc:
            logger.exception("Image embedding failed.")
            raise RetrievalError(
                f"Could not generate image embedding: {exc}"
            ) from exc

    async def _vector_search(
        self,
        query_vector: list[float],
        limit: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_vector_store()

        if not query_vector:
            raise RetrievalError("Query embedding is empty.")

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

            return results

        except RetrievalError:
            raise
        except Exception as exc:
            logger.exception("Qdrant search failed.")
            raise RetrievalError(
                f"Vector search failed: {exc}"
            ) from exc

    @staticmethod
    def _normalize_result(result: Any) -> dict[str, Any]:
        """Normalize Qdrant results and preserve nested metadata."""

        if isinstance(result, dict):
            payload = result.get("payload") or {}
            result_id = result.get("id")
            score = result.get("score", 0.0)
        else:
            payload = getattr(result, "payload", {}) or {}
            result_id = getattr(result, "id", None)
            score = getattr(result, "score", 0.0)

        if not isinstance(payload, dict):
            payload = {}

        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        normalized = {**metadata, **payload}

        normalized["id"] = result_id
        normalized["vector_score"] = float(score or 0.0)

        normalized["text"] = (
            normalized.get("text")
            or normalized.get("extracted_text")
            or ""
        )

        normalized["filename"] = (
            normalized.get("filename")
            or normalized.get("source")
        )

        normalized["source"] = (
            normalized.get("source")
            or normalized.get("filename")
        )

        return normalized

    @staticmethod
    def _remove_duplicates(
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        unique = []
        seen = set()

        for item in results:
            identity = item.get("id")

            if identity is None:
                identity = (
                    item.get("document_id"),
                    item.get("filename"),
                    item.get("page_number"),
                    item.get("chunk_index"),
                    item.get("text"),
                )

            identity = str(identity)

            if identity in seen:
                continue

            seen.add(identity)
            unique.append(item)

        return unique

    def _rerank_results(
        self,
        query: str,
        results: list[dict[str, Any]],
        final_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank text chunks while preserving their original metadata."""

        text_results = []
        visual_results = []

        for item in results:
            text = item.get("text", "")
            content_type = item.get("content_type", "text")

            if isinstance(text, str) and text.strip():
                text_results.append(item)
            elif content_type in {"image", "visual"}:
                visual_results.append(item)

        try:
            reranked = self.reranking_service.rerank(
                query=query,
                retrieved_chunks=text_results,
                top_k=len(text_results),
            )

            if not isinstance(reranked, list):
                reranked = text_results

        except Exception:
            logger.exception("Reranking failed; using vector ranking.")
            reranked = text_results

        # Match reranked chunks back to their original metadata.
        originals = {
            str(item.get("id")): item
            for item in text_results
            if item.get("id") is not None
        }

        merged = []

        for item in reranked:
            if not isinstance(item, dict):
                continue

            original = originals.get(str(item.get("id")), {})
            merged.append({**original, **item})

        merged.extend(visual_results)

        # Keep a stable score order if the reranker has no score.
        merged.sort(
            key=lambda item: (
                float(item.get("relevance_score", 0.0) or 0.0),
                float(item.get("vector_score", 0.0) or 0.0),
            ),
            reverse=True,
        )

        return merged[:final_k]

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
            raise ValueError("Retrieval limits must be positive.")

        selected_final_k = min(selected_final_k, selected_top_k)

        query_vector = await self._generate_text_embedding(query)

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

        # Extra safety: do not allow another document into the context.
        if document_id:
            normalized = [
                item for item in normalized
                if str(item.get("document_id")) == str(document_id)
            ]

        unique_results = self._remove_duplicates(normalized)

        final_results = self._rerank_results(
            query=query,
            results=unique_results,
            final_k=selected_final_k,
        )

        logger.info(
            "Retrieval completed. Document=%s, candidates=%d, final=%d",
            document_id or "all",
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

    async def search_image(
        self,
        image_path: str,
        top_k: int | None = None,
        document_id: str | None = None,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:

        if not image_path:
            raise ValueError("Image path cannot be empty.")

        self._validate_vector_store()

        selected_top_k = (
            self.top_k if top_k is None else top_k
        )

        if selected_top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_vector = await self._generate_image_embedding(image_path)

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

        if document_id:
            normalized = [
                item for item in normalized
                if str(item.get("document_id")) == str(document_id)
            ]

        results = self._remove_duplicates(normalized)

        return {
            "query_type": "image",
            "collection": self.collection_name,
            "document_id": document_id,
            "total_retrieved": len(raw_results),
            "total_unique": len(results),
            "total_results": len(results),
            "results": results[:selected_top_k],
            "status": "success",
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "configured": self.vector_store is not None,
            "collection_name": self.collection_name,
            "top_k": self.top_k,
            "final_k": self.final_k,
            "embedding_model": getattr(
                self.embedding_service,
                "model",
                getattr(self.embedding_service, "MODEL_NAME", "unknown"),
            ),
            "reranking": "lexical",
        }


retrieval_service = RetrievalService()