
"""
Knowly - Legacy Embedding Compatibility Module

The primary embedding implementation is now:

    backend.services.multimodal_embeddings

Provider:
    Cloudflare Workers AI

Model:
    @cf/baai/bge-m3

This module preserves legacy import names without maintaining
a second embedding client.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.services.multimodal_embeddings import (
    multimodal_embedding_service,
)


logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingService:
    """Compatibility wrapper around the primary BGE-M3 service."""

    def __init__(self) -> None:
        self._service = multimodal_embedding_service

    @property
    def is_configured(self) -> bool:
        return self._service.is_configured

    @property
    def embedding_dimension(self) -> int | None:
        return self._service.embedding_dimension

    async def embed_text(self, text: str) -> list[float]:
        try:
            return await self._service.embed_text(text)

        except Exception as exc:
            raise EmbeddingError(str(exc)) from exc

    async def embed_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        try:
            return await self._service.embed_text_batch(texts)

        except Exception as exc:
            raise EmbeddingError(str(exc)) from exc

    async def health_check(self) -> dict[str, Any]:
        return await self._service.health_check()

    def get_embedding_dimension(self) -> int | None:
        return self._service.embedding_dimension


# Legacy shared instance.
embedding_service = EmbeddingService()
