
"""
Knowly - Document Reranking Service

Combines semantic vector relevance and lexical relevance.
Preserves retrieved chunks and source metadata.
"""

from __future__ import annotations

import logging
import re

from collections import Counter
from typing import Any


logger = logging.getLogger(__name__)


class RerankerError(Exception):
    """Raised when document reranking fails."""


class Reranker:
    """Rank retrieved chunks using vector and lexical relevance."""

    DEFAULT_TOP_K = 5

    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were",
        "what", "which", "who", "when", "where", "why",
        "how", "does", "do", "did", "can", "could",
        "would", "should", "will", "to", "of", "in",
        "on", "at", "for", "from", "with", "by",
        "and", "or", "but", "as", "it", "this",
        "that", "these", "those", "be", "been",
        "being", "has", "have", "had", "about",
        "explain", "describe", "tell", "me",
    }

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = 0.0,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if min_score < 0:
            raise ValueError("min_score cannot be negative.")

        self.top_k = top_k
        self.min_score = min_score

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        return [
            token for token in tokens
            if token not in cls.STOP_WORDS
        ]

    def _calculate_score(
        self,
        query: str,
        document_text: str,
    ) -> float:
        query_tokens = self._tokenize(query)
        document_tokens = self._tokenize(document_text)

        if not query_tokens or not document_tokens:
            return 0.0

        query_terms = set(query_tokens)
        document_frequency = Counter(document_tokens)

        matched_terms = query_terms.intersection(
            document_frequency
        )

        coverage = len(matched_terms) / len(query_terms)

        if not matched_terms:
            return 0.0

        term_frequency = sum(
            min(document_frequency[token], 3) / 3
            for token in matched_terms
        ) / len(query_terms)

        phrase_bonus = (
            0.15
            if query.strip().lower() in document_text.lower()
            else 0.0
        )

        score = (
            0.65 * coverage
            + 0.35 * term_frequency
            + phrase_bonus
        )

        return min(round(score, 6), 1.0)

    @staticmethod
    def _get_chunk_text(chunk: dict[str, Any]) -> str:
        text = (
            chunk.get("text")
            or chunk.get("extracted_text")
            or ""
        )

        return text.strip() if isinstance(text, str) else ""

    @staticmethod
    def _get_vector_score(chunk: dict[str, Any]) -> float:
        score = chunk.get("vector_score", 0.0)

        try:
            return float(score or 0.0)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _remove_duplicates(
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        unique_chunks = []
        seen = set()

        for chunk in chunks:
            text = Reranker._get_chunk_text(chunk)

            if not text:
                continue

            document_id = (
                chunk.get("document_id")
                or chunk.get("filename")
                or "unknown"
            )

            identity = (
                document_id,
                text.casefold(),
            )

            if identity in seen:
                continue

            seen.add(identity)
            unique_chunks.append(chunk)

        return unique_chunks

    def rerank(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not retrieved_chunks:
            return []

        if not all(isinstance(chunk, dict) for chunk in retrieved_chunks):
            raise RerankerError(
                "Retrieved chunks must be dictionaries."
            )

        selected_top_k = (
            top_k if top_k is not None else self.top_k
        )

        if selected_top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        unique_chunks = self._remove_duplicates(
            retrieved_chunks
        )

        scored_chunks = []

        for chunk in unique_chunks:
            text = self._get_chunk_text(chunk)

            lexical_score = self._calculate_score(
                query,
                text,
            )

            vector_score = self._get_vector_score(chunk)

            # Vector similarity remains the primary signal.
            # Lexical matching provides an additional ranking signal.
            combined_score = (
                0.75 * vector_score
                + 0.25 * lexical_score
            )

            ranked_chunk = dict(chunk)

            ranked_chunk["vector_score"] = vector_score
            ranked_chunk["relevance_score"] = lexical_score
            ranked_chunk["combined_score"] = round(
                combined_score,
                6,
            )

            scored_chunks.append(ranked_chunk)

        scored_chunks.sort(
            key=lambda item: item["combined_score"],
            reverse=True,
        )

        results = scored_chunks[:selected_top_k]

        logger.info(
            "Reranking completed: received=%d, unique=%d, returned=%d",
            len(retrieved_chunks),
            len(unique_chunks),
            len(results),
        )

        return results

    def rerank_batch(
        self,
        queries: list[str],
        retrieved_results: list[list[dict[str, Any]]],
        top_k: int | None = None,
    ) -> list[list[dict[str, Any]]]:

        if len(queries) != len(retrieved_results):
            raise ValueError(
                "Queries and retrieved results must have "
                "the same number of entries."
            )

        return [
            self.rerank(query, chunks, top_k)
            for query, chunks in zip(queries, retrieved_results)
        ]


reranker = Reranker()
