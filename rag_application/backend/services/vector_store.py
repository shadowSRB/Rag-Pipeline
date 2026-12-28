
"""
Knowly - Qdrant Vector Store

Handles persistent vector storage and similarity search.

Collections:
    - knowly_text_v1
    - knowly_multimodal_v1

Uses local Qdrant storage. No cloud database required.
"""

from __future__ import annotations

import logging
import math
import uuid

from pathlib import Path
from typing import Any, Optional

from qdrant_client import QdrantClient, models


logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when a vector store operation fails."""


class VectorStore:
    """Persistent Qdrant vector database manager."""

    TEXT_COLLECTION = "knowly_text_v1"
    MULTIMODAL_COLLECTION = "knowly_multimodal_v1"

    def __init__(
        self,
        storage_path: str = "data/qdrant_storage",
    ) -> None:

        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        try:
            self.client = QdrantClient(
                path=str(self.storage_path.resolve())
            )

        except Exception as exc:
            raise VectorStoreError(
                f"Could not initialize Qdrant: {exc}"
            ) from exc

        logger.info(
            "Qdrant initialized at %s",
            self.storage_path.resolve(),
        )

    # ==================================================
    # VALIDATION
    # ==================================================

    def _validate_collection_name(
        self,
        collection_name: str,
    ) -> None:

        allowed = {
            self.TEXT_COLLECTION,
            self.MULTIMODAL_COLLECTION,
        }

        if collection_name not in allowed:
            raise VectorStoreError(
                f"Unsupported collection: {collection_name}. "
                f"Allowed collections: {sorted(allowed)}"
            )

    @staticmethod
    def _validate_vector(
        vector: list[float],
    ) -> None:

        if not isinstance(vector, list) or not vector:
            raise VectorStoreError(
                "Embedding vector cannot be empty."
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

    # ==================================================
    # COLLECTION MANAGEMENT
    # ==================================================

    def _ensure_collection(
        self,
        collection_name: str,
        vector_size: int,
    ) -> None:

        self._validate_collection_name(collection_name)

        if vector_size <= 0:
            raise VectorStoreError(
                "Vector dimension must be positive."
            )

        try:
            exists = self.client.collection_exists(
                collection_name
            )

            if not exists:

                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )

                logger.info(
                    "Created collection '%s' with dimension %d",
                    collection_name,
                    vector_size,
                )

                return

            collection_info = self.client.get_collection(
                collection_name=collection_name
            )

            vector_config = (
                collection_info.config.params.vectors
            )

            if isinstance(vector_config, dict):
                raise VectorStoreError(
                    "Named vectors are not supported by this "
                    "initial implementation."
                )

            existing_size = vector_config.size

            if existing_size != vector_size:
                raise VectorStoreError(
                    f"Dimension mismatch in '{collection_name}'. "
                    f"Existing: {existing_size}, "
                    f"received: {vector_size}. "
                    "Use the same embedding model and dimensions "
                    "for this collection."
                )

        except VectorStoreError:
            raise

        except Exception as exc:
            raise VectorStoreError(
                f"Could not verify collection "
                f"'{collection_name}': {exc}"
            ) from exc

    # ==================================================
    # PAYLOAD PREPARATION
    # ==================================================

    @staticmethod
    def _prepare_payload(
        metadata: Optional[dict[str, Any]],
        text: str,
        document_id: str,
    ) -> dict[str, Any]:

        payload = dict(metadata or {})

        payload["text"] = text
        payload["document_id"] = document_id

        return payload

    # ==================================================
    # ADD DOCUMENTS
    # ==================================================

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
        collection_name: str = MULTIMODAL_COLLECTION,
    ) -> list[str]:

        self._validate_collection_name(collection_name)

        if not documents:
            return []

        if len(documents) != len(embeddings):
            raise VectorStoreError(
                "Number of documents must match number of embeddings."
            )

        vector_size = len(embeddings[0])

        self._validate_vector(embeddings[0])

        self._ensure_collection(
            collection_name,
            vector_size,
        )

        points = []
        point_ids = []

        for document, embedding in zip(
            documents,
            embeddings,
        ):

            self._validate_vector(embedding)

            if len(embedding) != vector_size:
                raise VectorStoreError(
                    "All embeddings in a batch must have "
                    "the same dimension."
                )

            text = document.get("text", "")
            document_id = document.get("document_id")

            if not document_id:
                raise VectorStoreError(
                    "Every document must have a document_id."
                )

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                raise VectorStoreError(
                    "Document metadata must be a dictionary."
                )

            point_id = str(uuid.uuid4())

            payload = self._prepare_payload(
                metadata=metadata,
                text=text,
                document_id=str(document_id),
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=[
                        float(value)
                        for value in embedding
                    ],
                    payload=payload,
                )
            )

            point_ids.append(point_id)

        try:
            self.client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )

            logger.info(
                "Stored %d vectors in '%s'",
                len(points),
                collection_name,
            )

            return point_ids

        except Exception as exc:
            raise VectorStoreError(
                f"Could not store document vectors: {exc}"
            ) from exc

    # ==================================================
    # VECTOR SEARCH
    # ==================================================

    def search(
        self,
        query_vector: list[float],
        collection_name: str = MULTIMODAL_COLLECTION,
        limit: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:

        self._validate_collection_name(collection_name)
        self._validate_vector(query_vector)

        if limit <= 0:
            raise VectorStoreError(
                "Search limit must be positive."
            )

        if not self.client.collection_exists(collection_name):
            return []

        self._ensure_collection(
            collection_name,
            len(query_vector),
        )

        query_filter = None

        if filters:
            conditions = []

            for key, value in filters.items():

                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )

            query_filter = models.Filter(
                must=conditions
            )

        try:
            response = self.client.query_points(
                collection_name=collection_name,
                query=[
                    float(value)
                    for value in query_vector
                ],
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )

            results = []

            for point in response.points:

                payload = point.payload or {}

                results.append(
                    {
                        "id": str(point.id),
                        "score": float(point.score),
                        "payload": payload,
                        "metadata": payload,
                        "text": payload.get("text", ""),
                    }
                )

            return results

        except Exception as exc:
            raise VectorStoreError(
                f"Vector search failed: {exc}"
            ) from exc

    # ==================================================
    # DELETE DOCUMENT
    # ==================================================

    def delete_document(
        self,
        document_id: str,
        collection_name: str = MULTIMODAL_COLLECTION,
    ) -> bool:

        self._validate_collection_name(collection_name)

        if not document_id:
            raise VectorStoreError(
                "document_id cannot be empty."
            )

        if not self.client.collection_exists(collection_name):
            return False

        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(
                                    value=str(document_id)
                                ),
                            )
                        ]
                    )
                ),
                wait=True,
            )

            logger.info(
                "Deleted vectors for document '%s' from '%s'",
                document_id,
                collection_name,
            )

            return True

        except Exception as exc:
            raise VectorStoreError(
                f"Could not delete document vectors: {exc}"
            ) from exc

    # ==================================================
    # COLLECTION INFORMATION
    # ==================================================

    def get_collection_info(
        self,
        collection_name: str = MULTIMODAL_COLLECTION,
    ) -> Optional[dict[str, Any]]:

        self._validate_collection_name(collection_name)

        if not self.client.collection_exists(collection_name):
            return None

        try:
            info = self.client.get_collection(
                collection_name=collection_name
            )

            return {
                "collection_name": collection_name,
                "points_count": info.points_count or 0,
                "status": str(info.status),
            }

        except Exception as exc:
            raise VectorStoreError(
                f"Could not get collection information: {exc}"
            ) from exc

    # ==================================================
    # CLOSE CONNECTION
    # ==================================================

    def close(self) -> None:

        try:
            self.client.close()
            logger.info("Qdrant client closed.")

        except Exception as exc:
            logger.warning(
                "Error while closing Qdrant: %s",
                exc,
            )


# ======================================================
# SHARED VECTOR STORE INSTANCE
# ======================================================

vector_store = VectorStore()
