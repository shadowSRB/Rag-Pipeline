
"""
Knowly - Document Reranking Service

Responsibilities:
- Rerank retrieved document chunks.
- Calculate question-content relevance.
- Remove duplicate results.
- Preserve source metadata.
- Return the most relevant chunks.
- Support configurable top-K selection.

Initial implementation:
Lightweight lexical relevance scoring.

No local ML model is loaded.
No fake AI inference is performed.
"""

import logging
import math
import re

from collections import Counter
from typing import Any


logger = logging.getLogger(__name__)


class RerankerError(Exception):
    """Raised when document reranking fails."""


class Reranker:
    """Rank retrieved document chunks by relevance."""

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

    # ---------------------------------------------------------
    # TEXT NORMALIZATION
    # ---------------------------------------------------------

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        """Convert text into normalized searchable tokens."""

        tokens = re.findall(
            r"\b[a-zA-Z0-9]+\b",
            text.lower(),
        )

        return [
            token
            for token in tokens
            if token not in cls.STOP_WORDS
        ]

    # ---------------------------------------------------------
    # RELEVANCE SCORING
    # ---------------------------------------------------------

    def _calculate_score(
        self,
        query: str,
        document_text: str,
    ) -> float:
        """
        Calculate lightweight lexical relevance.

        Scoring considers:
        - Query term overlap.
        - Term frequency.
        - Coverage of query terms.
        - Phrase matching.

        This is a lexical baseline, not semantic similarity.
        """

        query_tokens = self._tokenize(query)

        document_tokens = self._tokenize(document_text)

        if not query_tokens or not document_tokens:
            return 0.0

        query_frequency = Counter(query_tokens)
        document_frequency = Counter(document_tokens)

        unique_query_tokens = set(query_tokens)

        matched_tokens = (
            unique_query_tokens & set(document_frequency)
        )

        if not matched_tokens:
            return 0.0

        # Query coverage.
        coverage = (
            len(matched_tokens)
            / len(unique_query_tokens)
        )

        # Weighted term frequency.
        term_score = sum(
            min(document_frequency[token], 3)
            / 3
            for token in matched_tokens
        )

        term_score /= len(unique_query_tokens)

        # Small bonus for matching the complete query phrase.
        phrase_bonus = (
            0.15
            if query.lower().strip() in document_text.lower()
            else 0.0
        )

        score = (
            0.65 * coverage
            + 0.35 * term_score
            + phrase_bonus
        )

        return round(score, 6)

    # ---------------------------------------------------------
    # DUPLICATE REMOVAL
    # ---------------------------------------------------------

    @staticmethod
    def _get_chunk_text(
        chunk: dict[str, Any],
    ) -> str:
        """Retrieve text from a standardized chunk."""

        text = (
            chunk.get("text")
            or chunk.get("extracted_text")
            or ""
        )

        return text.strip() if isinstance(text, str) else ""

    @staticmethod
    def _remove_duplicates(
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Remove duplicate chunks using document and text identity."""

        unique_chunks = []
        seen = set()

        for chunk in chunks:

            text = Reranker._get_chunk_text(chunk)

            if not text:
                continue

            document_id = chunk.get("document_id")

            filename = chunk.get("filename")

            identity = (
                document_id or filename or "unknown",
                text.casefold(),
            )

            if identity in seen:
                continue

            seen.add(identity)

            unique_chunks.append(chunk)

        return unique_chunks

    # ---------------------------------------------------------
    # MAIN RERANKING
    # ---------------------------------------------------------

    def rerank(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Rerank retrieved chunks.

        Returns the most relevant chunks with an additional
        relevance_score field.

        Original metadata is preserved.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not retrieved_chunks:
            return []

        if not all(
            isinstance(chunk, dict)
            for chunk in retrieved_chunks
        ):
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

            score = self._calculate_score(
                query,
                text,
            )

            if score < self.min_score:
                continue

            ranked_chunk = dict(chunk)

            ranked_chunk["relevance_score"] = score

            scored_chunks.append(ranked_chunk)

        # Higher relevance scores come first.
        scored_chunks.sort(
            key=lambda item: item["relevance_score"],
            reverse=True,
        )

        results = scored_chunks[:selected_top_k]

        logger.info(
            "Reranked %d chunks into %d results.",
            len(unique_chunks),
            len(results),
        )

        return results

    # ---------------------------------------------------------
    # BATCH RERANKING
    # ---------------------------------------------------------

    def rerank_batch(
        self,
        queries: list[str],
        retrieved_results: list[list[dict[str, Any]]],
        top_k: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Rerank results for multiple queries."""

        if len(queries) != len(retrieved_results):
            raise ValueError(
                "Queries and retrieved results must have "
                "the same number of entries."
            )

        return [
            self.rerank(
                query=query,
                retrieved_chunks=chunks,
                top_k=top_k,
            )
            for query, chunks in zip(
                queries,
                retrieved_results,
            )
        ]


# Shared reranker instance.
reranker = Reranker()
