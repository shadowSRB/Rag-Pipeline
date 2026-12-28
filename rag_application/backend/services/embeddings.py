
"""
Knowly - Text Embeddings Service

Responsibilities:
- Generate text embeddings through remote inference.
- Communicate with a configurable embedding API.
- Support batch embedding generation.
- Validate API responses.
- Detect embedding dimensions dynamically.
- Handle API errors and timeouts.
- Never generate fake or random embeddings.

Architecture:
The primary embedding model is Qwen3-VL-Embedding-2B.
No embedding model is loaded locally.

API protocol:
This implementation expects an OpenAI-compatible embeddings endpoint.
A custom RunPod endpoint may require a different request adapter.
"""

import logging
import os
from typing import Any

import httpx


logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingService:
    """Remote text embedding client."""

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
    ) -> None:

        self.api_url = (
            api_url or os.getenv("MULTIMODAL_API_URL", "")
        ).strip()

        self.api_key = (
            api_key or os.getenv("MULTIMODAL_API_KEY", "")
        ).strip()

        self.model = (
            model or os.getenv(
                "MULTIMODAL_MODEL",
                "Qwen/Qwen3-VL-Embedding-2B",
            )
        ).strip()

        self.timeout = timeout
        self.embedding_dimension: int | None = None

    @property
    def is_configured(self) -> bool:
        """Check whether remote inference is configured."""

        return bool(self.api_url and self.api_key)

    def _validate_input(self, texts: list[str]) -> None:
        """Validate input before making API requests."""

        if not texts:
            raise ValueError("No text provided for embedding.")

        if not all(isinstance(text, str) for text in texts):
            raise ValueError("All embedding inputs must be strings.")

        if not all(text.strip() for text in texts):
            raise ValueError("Empty text cannot be embedded.")

        if not self.is_configured:
            raise EmbeddingError(
                "Remote embedding service is not configured. "
                "Set MULTIMODAL_API_URL and MULTIMODAL_API_KEY "
                "in your .env file."
            )

    async def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a single text."""

        results = await self.embed_batch([text])

        return results[0]

    async def embed_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple text inputs.

        Expected API response:

        {
            "data": [
                {
                    "index": 0,
                    "embedding": [0.1, 0.2, ...]
                }
            ]
        }

        Embedding dimensions are discovered from actual responses.
        """

        self._validate_input(texts)

        payload = {
            "model": self.model,
            "input": texts,
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                response = await client.post(
                    self.api_url,
                    json=payload,
                    headers=headers,
                )

                response.raise_for_status()

                response_data = response.json()

            embeddings = self._parse_response(
                response_data,
                expected_count=len(texts),
            )

            logger.info(
                "Generated %d text embeddings. Dimension: %d",
                len(embeddings),
                len(embeddings[0]),
            )

            return embeddings

        except httpx.TimeoutException as exc:
            raise EmbeddingError(
                "Embedding API request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:
            logger.error(
                "Embedding API returned HTTP %s",
                exc.response.status_code,
            )

            raise EmbeddingError(
                f"Embedding API error: HTTP "
                f"{exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise EmbeddingError(
                f"Unable to connect to embedding API: {exc}"
            ) from exc

        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(
                f"Invalid embedding API response: {exc}"
            ) from exc

    def _parse_response(
        self,
        response_data: dict[str, Any],
        expected_count: int,
    ) -> list[list[float]]:
        """Validate and normalize the API response."""

        if not isinstance(response_data, dict):
            raise ValueError("Expected a JSON object.")

        data = response_data.get("data")

        if not isinstance(data, list):
            raise ValueError(
                "API response does not contain a valid data array."
            )

        if len(data) != expected_count:
            raise ValueError(
                f"Expected {expected_count} embeddings, "
                f"received {len(data)}."
            )

        # Restore the original input order using API indices.
        indexed_embeddings = {}

        for item in data:

            if not isinstance(item, dict):
                raise ValueError("Invalid embedding entry.")

            index = item.get("index")

            if not isinstance(index, int):
                raise ValueError("Missing or invalid embedding index.")

            if index < 0 or index >= expected_count:
                raise ValueError("Embedding index out of range.")

            if index in indexed_embeddings:
                raise ValueError("Duplicate embedding index.")

            indexed_embeddings[index] = item.get("embedding")

        embeddings = []

        for index in range(expected_count):

            vector = indexed_embeddings.get(index)

            if not isinstance(vector, list) or not vector:
                raise ValueError(
                    f"Missing or empty embedding at index {index}."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in vector
            ):
                raise ValueError(
                    f"Invalid vector values at index {index}."
                )

            normalized_vector = [float(value) for value in vector]

            dimension = len(normalized_vector)

            if self.embedding_dimension is None:
                self.embedding_dimension = dimension

            elif dimension != self.embedding_dimension:
                raise ValueError(
                    "Embedding dimension mismatch. "
                    f"Expected {self.embedding_dimension}, "
                    f"received {dimension}."
                )

            embeddings.append(normalized_vector)

        return embeddings

    def get_embedding_dimension(self) -> int | None:
        """Return the dimension discovered from a real API response."""

        return self.embedding_dimension

    async def health_check(self) -> dict[str, Any]:
        """
        Check configuration status.

        This does not generate an embedding or claim
        that the remote service is operational.
        """

        if not self.is_configured:
            return {
                "configured": False,
                "available": False,
                "message": "Embedding API credentials are missing.",
            }

        return {
            "configured": True,
            "available": None,
            "model": self.model,
            "dimension": self.embedding_dimension,
            "message": (
                "Configuration detected. "
                "Actual availability requires an inference request."
            ),
        }


# Shared service instance.
embedding_service = EmbeddingService()
