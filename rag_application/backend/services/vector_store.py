
"""
Knowly - Zilliz Cloud Vector Store

Handles:
- Zilliz Cloud connection.
- Collection creation and management.
- Document and embedding insertion.
- Semantic similarity search.
- Full-document retrieval by document ID.
- Document deletion.
- Collection statistics.

Embedding architecture:
Cloudflare Workers AI BGE-M3 (1024 dimensions)
"""

from __future__ import annotations

import logging
import math
import threading
import uuid

from typing import Any, Optional

from pymilvus import DataType, MilvusClient

from backend.utils.config import settings


logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM EXCEPTION
# =========================================================

class VectorStoreError(Exception):
    """Raised when a vector database operation fails."""


# =========================================================
# VECTOR STORE
# =========================================================

class VectorStore:
    """Zilliz Cloud vector database manager."""

    MULTIMODAL_COLLECTION = settings.ZILLIZ_COLLECTION

    VECTOR_FIELD = "vector"
    VECTOR_DIMENSION = settings.ZILLIZ_VECTOR_DIMENSION

    QUERY_BATCH_SIZE = 1000

    FILTERABLE_FIELDS = {
        "document_id",
        "filename",
        "content_type",
        "page_number",
        "chunk_index",
        "source",
    }

    OUTPUT_FIELDS = [
        "document_id",
        "text",
        "metadata",
        "filename",
        "content_type",
        "page_number",
        "chunk_index",
        "source",
    ]

    def __init__(self) -> None:
        """Initialize without connecting immediately."""

        self.client: Optional[MilvusClient] = None
        self._lock = threading.RLock()

        logger.info(
            "Zilliz vector store configured. Collection: %s",
            self.MULTIMODAL_COLLECTION,
        )

    # =====================================================
    # CONNECTION MANAGEMENT
    # =====================================================

    def _ensure_connected(self) -> None:
        """Connect to Zilliz Cloud when required."""

        with self._lock:

            if self.client is not None:
                return

            if not settings.ZILLIZ_URI:
                raise VectorStoreError(
                    "ZILLIZ_URI is missing."
                )

            token = settings.ZILLIZ_TOKEN

            if not token:
                if (
                    settings.ZILLIZ_USER
                    and settings.ZILLIZ_PASSWORD
                ):
                    token = (
                        f"{settings.ZILLIZ_USER}:"
                        f"{settings.ZILLIZ_PASSWORD}"
                    )
                else:
                    raise VectorStoreError(
                        "Zilliz credentials are missing."
                    )

            try:
                self.client = MilvusClient(
                    uri=settings.ZILLIZ_URI,
                    token=token,
                )

                logger.info("Connected to Zilliz Cloud.")

            except Exception as exc:
                self.client = None

                raise VectorStoreError(
                    f"Could not connect to Zilliz Cloud: {exc}"
                ) from exc

    # =====================================================
    # VALIDATION
    # =====================================================

    def _validate_collection_name(
        self,
        collection_name: str,
    ) -> None:
        """Allow only the configured collection."""

        if collection_name != self.MULTIMODAL_COLLECTION:
            raise VectorStoreError(
                f"Unsupported collection: {collection_name}. "
                f"Configured collection: {self.MULTIMODAL_COLLECTION}"
            )

    @staticmethod
    def _validate_vector(
        vector: list[float],
    ) -> None:
        """Validate embedding values and dimensions."""

        if not isinstance(vector, list) or not vector:
            raise VectorStoreError(
                "Embedding vector cannot be empty."
            )

        if len(vector) != VectorStore.VECTOR_DIMENSION:
            raise VectorStoreError(
                f"Embedding must contain "
                f"{VectorStore.VECTOR_DIMENSION} values. "
                f"Received: {len(vector)}."
            )

        for value in vector:

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise VectorStoreError(
                    "Embedding vector must contain only numbers."
                )

            if not math.isfinite(float(value)):
                raise VectorStoreError(
                    "Embedding vector contains an invalid value."
                )

    # =====================================================
    # COLLECTION MANAGEMENT
    # =====================================================

    def _ensure_collection(
        self,
        collection_name: str,
    ) -> None:
        """Create the collection if it does not exist."""

        self._validate_collection_name(collection_name)
        self._ensure_connected()

        try:

            if self.client.has_collection(
                collection_name=collection_name
            ):
                self.client.load_collection(
                    collection_name=collection_name
                )
                return

            schema = MilvusClient.create_schema(
                auto_id=False,
                enable_dynamic_field=True,
            )

            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=64,
            )

            schema.add_field(
                field_name=self.VECTOR_FIELD,
                datatype=DataType.FLOAT_VECTOR,
                dim=self.VECTOR_DIMENSION,
            )

            schema.add_field(
                field_name="document_id",
                datatype=DataType.VARCHAR,
                max_length=128,
            )

            schema.add_field(
                field_name="text",
                datatype=DataType.VARCHAR,
                max_length=65535,
            )

            schema.add_field(
                field_name="metadata",
                datatype=DataType.JSON,
            )

            index_params = self.client.prepare_index_params()

            index_params.add_index(
                field_name=self.VECTOR_FIELD,
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )

            self.client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
            )

            self.client.load_collection(
                collection_name=collection_name
            )

            logger.info(
                "Created Zilliz collection '%s' with dimension %d.",
                collection_name,
                self.VECTOR_DIMENSION,
            )

        except VectorStoreError:
            raise

        except Exception as exc:
            raise VectorStoreError(
                f"Could not initialize collection "
                f"'{collection_name}': {exc}"
            ) from exc

    # =====================================================
    # PAYLOAD PREPARATION
    # =====================================================

    @staticmethod
    def _prepare_metadata(
        document: dict[str, Any],
    ) -> dict[str, Any]:
        """Prepare document metadata for Milvus."""

        metadata = document.get("metadata") or {}

        if not isinstance(metadata, dict):
            raise VectorStoreError(
                "Document metadata must be a dictionary."
            )

        metadata = dict(metadata)

        for key in VectorStore.FILTERABLE_FIELDS:
            value = document.get(key)

            if value is not None:
                metadata[key] = value

        return metadata

    @staticmethod
    def _escape_filter_string(value: str) -> str:
        """Escape strings used in Milvus filter expressions."""

        return value.replace("\\", "\\\\").replace('"', '\\"')

    # =====================================================
    # RESULT NORMALIZATION
    # =====================================================

    @staticmethod
    def _normalize_record(
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """Normalize a Zilliz query record."""

        metadata = record.get("metadata") or {}

        if not isinstance(metadata, dict):
            metadata = {}

        payload = {
            **metadata,
            **record,
        }

        text = payload.get("text", "")

        return {
            "id": str(record.get("id", "")),
            "document_id": payload.get("document_id"),
            "text": text,
            "filename": payload.get("filename"),
            "content_type": payload.get("content_type"),
            "page_number": payload.get("page_number"),
            "chunk_index": payload.get("chunk_index"),
            "source": payload.get("source"),
            "metadata": metadata,
            "payload": payload,
        }

    # =====================================================
    # ADD DOCUMENTS
    # =====================================================

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
        collection_name: str = MULTIMODAL_COLLECTION,
    ) -> list[str]:
        """Store document chunks and embeddings."""

        self._validate_collection_name(collection_name)

        if not documents:
            return []

        if len(documents) != len(embeddings):
            raise VectorStoreError(
                "Number of documents must match number of embeddings."
            )

        self._ensure_collection(collection_name)

        rows = []
        ids = []

        for document, embedding in zip(documents, embeddings):

            self._validate_vector(embedding)

            document_id = str(
                document.get("document_id") or ""
            )

            if not document_id:
                raise VectorStoreError(
                    "Every document must have a document_id."
                )

            text = str(document.get("text", ""))

            if len(text.encode("utf-8")) > 65535:
                raise VectorStoreError(
                    "Document text exceeds the 65535-byte limit."
                )

            metadata = self._prepare_metadata(document)

            vector_id = str(uuid.uuid4())

            row = {
                "id": vector_id,
                self.VECTOR_FIELD: [
                    float(value) for value in embedding
                ],
                "document_id": document_id,
                "text": text,
                "metadata": metadata,
            }

            for key in self.FILTERABLE_FIELDS:
                value = metadata.get(key)

                if value is not None:
                    row[key] = value

            rows.append(row)
            ids.append(vector_id)

        try:
            self.client.insert(
                collection_name=collection_name,
                data=rows,
            )

            logger.info(
                "Stored %d vectors in Zilliz collection '%s'.",
                len(rows),
                collection_name,
            )

            return ids

        except Exception as exc:
            raise VectorStoreError(
                f"Could not store document vectors: {exc}"
            ) from exc

    # =====================================================
    # SEMANTIC VECTOR SEARCH
    # =====================================================

    def search(
        self,
        query_vector: list[float],
        collection_name: str = MULTIMODAL_COLLECTION,
        limit: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Search for semantically similar document chunks."""

        self._validate_collection_name(collection_name)
        self._validate_vector(query_vector)

        if limit <= 0:
            raise VectorStoreError(
                "Search limit must be positive."
            )

        self._ensure_connected()

        try:

            if not self.client.has_collection(
                collection_name=collection_name
            ):
                return []

            self.client.load_collection(
                collection_name=collection_name
            )

            filter_parts = []

            for key, value in (filters or {}).items():

                if key not in self.FILTERABLE_FIELDS:
                    continue

                if isinstance(value, str):
                    safe_value = self._escape_filter_string(value)

                    filter_parts.append(
                        f'{key} == "{safe_value}"'
                    )

                elif (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    filter_parts.append(
                        f"{key} == {value}"
                    )

                elif isinstance(value, bool):
                    filter_parts.append(
                        f"{key} == {str(value).lower()}"
                    )

            filter_expression = " and ".join(filter_parts)

            response = self.client.search(
                collection_name=collection_name,
                anns_field=self.VECTOR_FIELD,
                data=[
                    [float(value) for value in query_vector]
                ],
                limit=limit,
                filter=filter_expression,
                output_fields=self.OUTPUT_FIELDS,
                search_params={
                    "metric_type": "COSINE",
                    "params": {},
                },
            )

            results = []

            hits = response[0] if response else []

            for hit in hits:

                entity = hit.get("entity") or {}

                metadata = entity.get("metadata") or {}

                payload = {
                    **metadata,
                    **entity,
                }

                results.append({
                    "id": str(hit.get("id", "")),
                    "score": float(
                        hit.get(
                            "distance",
                            hit.get("score", 0.0),
                        )
                    ),
                    "payload": payload,
                    "metadata": payload,
                    "text": entity.get("text", ""),
                })

            logger.info(
                "Zilliz semantic search returned %d records.",
                len(results),
            )

            return results

        except VectorStoreError:
            raise

        except Exception as exc:
            raise VectorStoreError(
                f"Vector search failed: {exc}"
            ) from exc

    # =====================================================
    # FULL DOCUMENT RETRIEVAL
    # =====================================================

    def get_document_chunks(
        self,
        document_id: str,
        collection_name: str = MULTIMODAL_COLLECTION,
        batch_size: int = QUERY_BATCH_SIZE,
    ) -> list[dict[str, Any]]:
        """
        Retrieve all indexed records belonging to one document.

        Unlike semantic search, this method does not require
        an embedding or similarity score.

        Uses paginated Zilliz queries.
        """

        self._validate_collection_name(collection_name)

        if not document_id:
            raise VectorStoreError(
                "document_id cannot be empty."
            )

        if batch_size <= 0 or batch_size > 1000:
            raise VectorStoreError(
                "batch_size must be between 1 and 1000."
            )

        self._ensure_connected()

        try:

            if not self.client.has_collection(
                collection_name=collection_name
            ):
                return []

            self.client.load_collection(
                collection_name=collection_name
            )

            safe_document_id = self._escape_filter_string(
                str(document_id)
            )

            filter_expression = (
                f'document_id == "{safe_document_id}"'
            )

            all_records = []
            offset = 0

            while True:

                records = self.client.query(
                    collection_name=collection_name,
                    filter=filter_expression,
                    output_fields=[
                        "id",
                        *self.OUTPUT_FIELDS,
                    ],
                    limit=batch_size,
                    offset=offset,
                )

                if not records:
                    break

                all_records.extend(records)

                logger.info(
                    "Full-document retrieval: document=%s, "
                    "batch=%d, total=%d",
                    document_id,
                    len(records),
                    len(all_records),
                )

                if len(records) < batch_size:
                    break

                offset += len(records)

                # Milvus/Zilliz limits offset + limit.
                if offset + batch_size > 16384:
                    logger.warning(
                        "Reached the Zilliz query pagination limit "
                        "for document %s.",
                        document_id,
                    )
                    break

            normalized = [
                self._normalize_record(record)
                for record in all_records
            ]

            # Ensure that only the requested document is returned.
            normalized = [
                record
                for record in normalized
                if str(record.get("document_id")) == str(document_id)
            ]

            # Sort by page and chunk position.
            normalized.sort(
                key=lambda item: (
                    self._safe_sort_value(item.get("page_number")),
                    self._safe_sort_value(item.get("chunk_index")),
                    item.get("id", ""),
                )
            )

            logger.info(
                "Full-document retrieval completed. "
                "Document=%s, records=%d",
                document_id,
                len(normalized),
            )

            return normalized

        except VectorStoreError:
            raise

        except Exception as exc:
            raise VectorStoreError(
                f"Could not retrieve document chunks: {exc}"
            ) from exc

    @staticmethod
    def _safe_sort_value(value: Any) -> int:
        """Convert metadata values into safe sorting integers."""

        try:
            if value is None:
                return -1

            return int(value)

        except (TypeError, ValueError):
            return -1

    # =====================================================
    # DELETE DOCUMENT
    # =====================================================

    def delete_document(
        self,
        document_id: str,
        collection_name: str = MULTIMODAL_COLLECTION,
    ) -> bool:
        """Delete all vectors belonging to a document."""

        self._validate_collection_name(collection_name)

        if not document_id:
            raise VectorStoreError(
                "document_id cannot be empty."
            )

        self._ensure_connected()

        try:

            if not self.client.has_collection(
                collection_name=collection_name
            ):
                return False

            safe_document_id = self._escape_filter_string(
                str(document_id)
            )

            self.client.delete(
                collection_name=collection_name,
                filter=f'document_id == "{safe_document_id}"',
            )

            logger.info(
                "Deleted vectors for document '%s'.",
                document_id,
            )

            return True

        except Exception as exc:
            raise VectorStoreError(
                f"Could not delete document vectors: {exc}"
            ) from exc

    # =====================================================
    # COLLECTION INFORMATION
    # =====================================================

    def get_collection_info(
        self,
        collection_name: str = MULTIMODAL_COLLECTION,
    ) -> Optional[dict[str, Any]]:
        """Return collection statistics."""

        self._validate_collection_name(collection_name)
        self._ensure_connected()

        try:

            if not self.client.has_collection(
                collection_name=collection_name
            ):
                return None

            stats = self.client.get_collection_stats(
                collection_name=collection_name
            )

            return {
                "collection_name": collection_name,
                "points_count": int(
                    stats.get("row_count", 0)
                ),
                "status": "connected",
            }

        except Exception as exc:
            raise VectorStoreError(
                f"Could not get collection information: {exc}"
            ) from exc

    # =====================================================
    # CLOSE CONNECTION
    # =====================================================

    def close(self) -> None:
        """Close the Zilliz connection."""

        with self._lock:

            if self.client is None:
                return

            try:
                close_method = getattr(
                    self.client,
                    "close",
                    None,
                )

                if callable(close_method):
                    close_method()

                logger.info("Zilliz connection closed.")

            except Exception as exc:
                logger.warning(
                    "Error while closing Zilliz connection: %s",
                    exc,
                )

            finally:
                self.client = None


# =========================================================
# SHARED VECTOR STORE INSTANCE
# =========================================================

vector_store = VectorStore()
