
"""
Knowly - Cloudflare Workers AI Embedding Service

Provider:
    Cloudflare Workers AI

Model:
    @cf/baai/bge-m3

Responsibilities:
    - Generate text query embeddings.
    - Generate document embeddings.
    - Generate batch text embeddings.
    - Validate embedding dimensions and numerical values.
    - Support asynchronous API requests.
    - Provide embedding service health status.

Architecture:
    Text -> Cloudflare BGE-M3 -> 1024-dimensional vector

    Image -> Gemini analysis -> Text description
          -> Cloudflare BGE-M3 -> 1024-dimensional vector

BGE-M3 is used exclusively for text embeddings.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import httpx

from backend.utils.config import settings


logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM EXCEPTION
# =========================================================

class MultimodalEmbeddingError(Exception):
    """Raised when embedding generation fails."""


# =========================================================
# EMBEDDING SERVICE
# =========================================================

class MultimodalEmbeddingService:
    """Cloudflare Workers AI BGE-M3 text embedding service."""

    MODEL_NAME = "@cf/baai/bge-m3"

    EXPECTED_DIMENSION = 1024

    MAX_BATCH_SIZE = 32

    def __init__(self) -> None:

        self.model_name = settings.MULTIMODAL_MODEL

        self.api_url = settings.MULTIMODAL_API_URL

        self.api_key = settings.MULTIMODAL_API_KEY

        self.embedding_dimension = self.EXPECTED_DIMENSION

        self.timeout = httpx.Timeout(
            60.0,
            connect=15.0,
        )

    # =====================================================
    # CONFIGURATION
    # =====================================================

    @property
    def is_configured(self) -> bool:
        """Check whether Cloudflare credentials are available."""

        return bool(
            self.model_name
            and self.api_url
            and self.api_key
        )

    @property
    def model(self) -> str:
        """Return the configured embedding model."""

        return self.model_name

    @property
    def is_loaded(self) -> bool:
        """
        Compatibility property.

        Cloudflare hosts the model remotely.
        No local model loading is required.
        """

        return self.is_configured

    # =====================================================
    # ENDPOINT
    # =====================================================

    def _get_endpoint(self) -> str:
        """Build the Cloudflare Workers AI model endpoint."""

        if not self.api_url:
            raise MultimodalEmbeddingError(
                "MULTIMODAL_API_URL is not configured."
            )

        if not self.model_name:
            raise MultimodalEmbeddingError(
                "MULTIMODAL_MODEL is not configured."
            )

        endpoint = self.api_url.rstrip("/")

        if endpoint.endswith("/ai/run"):
            endpoint = f"{endpoint}/{self.model_name}"

        elif not endpoint.endswith(self.model_name):
            endpoint = f"{endpoint}/{self.model_name}"

        return endpoint

    # =====================================================
    # INPUT VALIDATION
    # =====================================================

    @staticmethod
    def _validate_text(text: str) -> None:
        """Validate a single text input."""

        if not isinstance(text, str):
            raise ValueError(
                "Embedding input must be a string."
            )

        if not text.strip():
            raise ValueError(
                "Embedding input cannot be empty."
            )

    @classmethod
    def _validate_text_batch(
        cls,
        texts: list[str],
    ) -> None:
        """Validate a batch of text inputs."""

        if not isinstance(texts, list) or not texts:
            raise ValueError(
                "Text batch cannot be empty."
            )

        for text in texts:
            cls._validate_text(text)

    # =====================================================
    # RESPONSE VALIDATION
    # =====================================================

    def _validate_embeddings(
        self,
        embeddings: Any,
        expected_count: int,
    ) -> list[list[float]]:
        """Validate vectors returned by Cloudflare."""

        if not isinstance(embeddings, list):
            raise MultimodalEmbeddingError(
                "Cloudflare returned an invalid embedding format."
            )

        # Handle one vector returned as a flat list.
        if (
            expected_count == 1
            and embeddings
            and isinstance(embeddings[0], (int, float))
        ):
            embeddings = [embeddings]

        if len(embeddings) != expected_count:
            raise MultimodalEmbeddingError(
                f"Expected {expected_count} embeddings, "
                f"received {len(embeddings)}."
            )

        validated_embeddings = []

        for vector in embeddings:

            if not isinstance(vector, list) or not vector:
                raise MultimodalEmbeddingError(
                    "Cloudflare returned an empty embedding."
                )

            validated_vector = []

            for value in vector:

                if isinstance(value, bool):
                    raise MultimodalEmbeddingError(
                        "Embedding contains an invalid value."
                    )

                try:
                    number = float(value)

                except (TypeError, ValueError) as exc:
                    raise MultimodalEmbeddingError(
                        "Embedding contains a non-numeric value."
                    ) from exc

                if not math.isfinite(number):
                    raise MultimodalEmbeddingError(
                        "Embedding contains an invalid numerical value."
                    )

                validated_vector.append(number)

            if len(validated_vector) != self.EXPECTED_DIMENSION:
                raise MultimodalEmbeddingError(
                    f"Expected {self.EXPECTED_DIMENSION} dimensions, "
                    f"received {len(validated_vector)}."
                )

            validated_embeddings.append(
                validated_vector
            )

        return validated_embeddings

    # =====================================================
    # CLOUDFLARE API REQUEST
    # =====================================================

    async def _request(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Send a batch of text inputs to Cloudflare."""

        self._validate_text_batch(texts)

        if len(texts) > self.MAX_BATCH_SIZE:
            raise ValueError(
                f"Maximum batch size is {self.MAX_BATCH_SIZE}."
            )

        if not self.is_configured:
            raise MultimodalEmbeddingError(
                "Cloudflare Workers AI is not configured. "
                "Check MULTIMODAL_API_URL, "
                "MULTIMODAL_API_KEY and MULTIMODAL_MODEL."
            )

        endpoint = self._get_endpoint()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "text": [
                text.strip()
                for text in texts
            ]
        }

        try:

            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                response = await client.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                )

                response.raise_for_status()

                body = response.json()

        except httpx.HTTPStatusError as exc:

            status_code = exc.response.status_code

            logger.error(
                "Cloudflare embedding API returned HTTP %s.",
                status_code,
            )

            raise MultimodalEmbeddingError(
                f"Cloudflare embedding request failed "
                f"with HTTP {status_code}."
            ) from exc

        except httpx.RequestError as exc:

            logger.exception(
                "Could not connect to Cloudflare Workers AI."
            )

            raise MultimodalEmbeddingError(
                "Cloudflare connection failed."
            ) from exc

        except ValueError as exc:

            raise MultimodalEmbeddingError(
                "Cloudflare returned an invalid JSON response."
            ) from exc

        # -------------------------------------------------
        # RESPONSE EXTRACTION
        # -------------------------------------------------

        if not isinstance(body, dict):
            raise MultimodalEmbeddingError(
                "Cloudflare returned an invalid response."
            )

        if body.get("success") is False:

            errors = body.get("errors", [])

            logger.error(
                "Cloudflare reported an unsuccessful request."
            )

            raise MultimodalEmbeddingError(
                f"Cloudflare embedding request was unsuccessful. "
                f"Error details: {errors}"
            )

        result = body.get("result", body)

        if not isinstance(result, dict):
            raise MultimodalEmbeddingError(
                "Cloudflare returned an unexpected result."
            )

        vectors = (
            result.get("data")
            or result.get("embeddings")
        )

        # Support wrapped embedding objects.
        if (
            isinstance(vectors, list)
            and vectors
            and isinstance(vectors[0], dict)
        ):
            vectors = [
                item.get("embedding")
                for item in vectors
            ]

        return self._validate_embeddings(
            embeddings=vectors,
            expected_count=len(texts),
        )

    # =====================================================
    # QUERY EMBEDDINGS
    # =====================================================

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a user query."""

        self._validate_text(text)

        embeddings = await self._request([text])

        return embeddings[0]

    async def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """Backward-compatible text embedding method."""

        return await self.embed_query(text)

    # =====================================================
    # DOCUMENT EMBEDDINGS
    # =====================================================

    async def embed_document(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a document passage."""

        self._validate_text(text)

        embeddings = await self._request([text])

        return embeddings[0]

    async def embed_text_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple document chunks.

        Automatically divides large batches into smaller
        requests to avoid oversized API requests.
        """

        self._validate_text_batch(texts)

        all_embeddings = []

        for start in range(
            0,
            len(texts),
            self.MAX_BATCH_SIZE,
        ):

            batch = texts[
                start:start + self.MAX_BATCH_SIZE
            ]

            embeddings = await self._request(batch)

            all_embeddings.extend(embeddings)

        return all_embeddings

    # =====================================================
    # IMAGE EMBEDDINGS
    # =====================================================

    async def embed_image(
        self,
        image_path: str,
    ) -> list[float]:
        """
        Direct image embeddings are not supported.

        Use Gemini to analyse the image and embed
        its textual description instead.
        """

        raise NotImplementedError(
            "BGE-M3 is a text-only embedding model. "
            "Use Gemini to analyse the image and embed "
            "its textual description instead."
        )

    async def embed_image_batch(
        self,
        image_paths: list[str],
    ) -> list[list[float]]:

        raise NotImplementedError(
            "BGE-M3 does not support image embeddings."
        )

    async def embed_multimodal_document(
        self,
        text: str,
        image_path: str,
    ) -> list[float]:

        raise NotImplementedError(
            "Direct image-text embeddings are not supported. "
            "Use Gemini image analysis followed by text embedding."
        )

    # =====================================================
    # MIXED EMBEDDINGS
    # =====================================================

    async def embed_mixed(
        self,
        texts: list[str] | None = None,
        image_paths: list[str] | None = None,
    ) -> list[list[float]]:
        """
        Generate text embeddings.

        Image paths are rejected because BGE-M3 is text-only.
        """

        texts = texts or []
        image_paths = image_paths or []

        if image_paths:
            raise NotImplementedError(
                "Image embeddings are not supported by BGE-M3. "
                "Convert images into textual descriptions first."
            )

        if not texts:
            raise ValueError(
                "Provide at least one text input."
            )

        return await self.embed_text_batch(texts)

    async def embed_text_image_pair(
        self,
        text: str,
        image_path: str,
    ) -> dict[str, list[float]]:

        raise NotImplementedError(
            "BGE-M3 supports text embeddings only. "
            "Use the Gemini-generated image description "
            "as text instead."
        )

    # =====================================================
    # STATUS
    # =====================================================

    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension."""

        return self.EXPECTED_DIMENSION

    async def health_check(self) -> dict[str, Any]:
        """Return embedding service configuration status."""

        configured = self.is_configured

        return {
            "configured": configured,
            "provider": "Cloudflare Workers AI",
            "model": self.model_name,
            "device": "remote",
            "loaded": configured,
            "dimension": self.EXPECTED_DIMENSION,
            "available": configured,
            "message": (
                "Cloudflare BGE-M3 is configured."
                if configured
                else "Cloudflare credentials or endpoint are missing."
            ),
        }

    # =====================================================
    # CLEANUP
    # =====================================================

    async def close(self) -> None:
        """No local model resources need to be released."""

        logger.info(
            "Cloudflare embedding service closed."
        )


# =========================================================
# SHARED SERVICE INSTANCE
# =========================================================

multimodal_embedding_service = MultimodalEmbeddingService()
