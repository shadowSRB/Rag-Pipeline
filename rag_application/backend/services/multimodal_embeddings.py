
"""
Knowly - Local Multimodal Embeddings Service

Model:
    nvidia/llama-nemotron-embed-vl-1b-v2

Responsibilities:
    - Generate text query embeddings.
    - Generate text document embeddings.
    - Generate image embeddings.
    - Generate combined image-text embeddings.
    - Support batch processing.
    - Validate embedding dimensions.
    - Run inference locally on CPU.
    - Never generate fake or random embeddings.

No RunPod endpoint or API key required.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import os
import threading

from pathlib import Path
from typing import Any

import numpy as np
import torch

from PIL import Image


logger = logging.getLogger(__name__)


class MultimodalEmbeddingError(Exception):
    """Raised when local embedding generation fails."""


class MultimodalEmbeddingService:
    """Local NVIDIA Nemotron multimodal embedding service."""

    MODEL_NAME = "nvidia/llama-nemotron-embed-vl-1b-v2"
    EXPECTED_DIMENSION = 2048

    SUPPORTED_IMAGE_FORMATS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
        batch_size: int = 1,
        max_image_size: int = 20 * 1024 * 1024,
    ) -> None:

        self.model_name = (
            model_name
            or os.getenv("MULTIMODAL_MODEL", self.MODEL_NAME)
        ).strip()

        self.device = device
        self.batch_size = max(1, batch_size)
        self.max_image_size = max_image_size

        self.embedding_dimension: int | None = None

        self._model = None
        self._model_lock = threading.RLock()

        self._loaded = False

    # ---------------------------------------------------------
    # CONFIGURATION
    # ---------------------------------------------------------

    @property
    def is_configured(self) -> bool:
        """Check local model configuration."""

        return bool(
            self.model_name
            and self.device == "cpu"
        )

    @property
    def is_loaded(self) -> bool:
        """Check whether the model has been loaded."""

        return self._loaded and self._model is not None

    # ---------------------------------------------------------
    # MODEL LOADING
    # ---------------------------------------------------------

    def load_model(self) -> None:
        """
        Load NVIDIA Nemotron locally.

        The first execution downloads model files from Hugging Face.
        Subsequent executions use the local Hugging Face cache.

        BF16 reduces memory usage compared with FP32.
        """

        if self.is_loaded:
            return

        with self._model_lock:

            if self.is_loaded:
                return

            try:
                from sentence_transformers import SentenceTransformer

                dtype_name = os.getenv(
                    "MULTIMODAL_DTYPE",
                    "bfloat16",
                ).lower()

                if dtype_name == "bfloat16":
                    model_dtype = torch.bfloat16

                elif dtype_name == "float32":
                    model_dtype = torch.float32

                else:
                    raise MultimodalEmbeddingError(
                        "MULTIMODAL_DTYPE must be "
                        "'bfloat16' or 'float32'."
                    )

                logger.info(
                    "Loading NVIDIA Nemotron model: %s",
                    self.model_name,
                )

                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    trust_remote_code=True,
                    model_kwargs={
                        "torch_dtype": model_dtype,
                    },
                )

                self._loaded = True

                logger.info(
                    "NVIDIA Nemotron model loaded successfully on CPU."
                )

            except Exception as exc:

                self._model = None
                self._loaded = False

                logger.exception(
                    "Failed to load NVIDIA Nemotron model."
                )

                raise MultimodalEmbeddingError(
                    "Could not load NVIDIA Nemotron locally. "
                    "Check your dependencies, available RAM, "
                    "internet connection, and Hugging Face model access. "
                    f"Details: {exc}"
                ) from exc

    def _get_model(self):
        """Return the loaded model."""

        if not self.is_loaded:
            self.load_model()

        return self._model

    # ---------------------------------------------------------
    # INPUT VALIDATION
    # ---------------------------------------------------------

    @staticmethod
    def _validate_text(text: str) -> None:
        """Validate text input."""

        if not isinstance(text, str):
            raise ValueError("Text input must be a string.")

        if not text.strip():
            raise ValueError("Text input cannot be empty.")

    def _validate_image(
        self,
        image_path: str | Path,
    ) -> Path:
        """Validate image file."""

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                "Image path must point to a file."
            )

        if path.suffix.lower() not in self.SUPPORTED_IMAGE_FORMATS:
            raise ValueError(
                f"Unsupported image format: {path.suffix}"
            )

        file_size = path.stat().st_size

        if file_size == 0:
            raise ValueError("Image file is empty.")

        if file_size > self.max_image_size:
            raise ValueError(
                "Image exceeds the maximum permitted size."
            )

        return path

    # ---------------------------------------------------------
    # IMAGE LOADING
    # ---------------------------------------------------------

    def _load_image(
        self,
        image_path: str | Path,
    ) -> Image.Image:
        """Load an image and convert it to RGB."""

        path = self._validate_image(image_path)

        try:
            with Image.open(path) as source:
                source.load()
                return source.convert("RGB")

        except Exception as exc:
            raise MultimodalEmbeddingError(
                f"Could not load image {path}: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # EMBEDDING VALIDATION
    # ---------------------------------------------------------

    def _validate_embeddings(
        self,
        embeddings: Any,
        expected_count: int,
    ) -> list[list[float]]:
        """Validate real model-generated embeddings."""

        if hasattr(embeddings, "detach"):
            embeddings = (
                embeddings.detach()
                .cpu()
                .numpy()
            )

        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()

        if not isinstance(embeddings, list):
            raise MultimodalEmbeddingError(
                "Model returned an invalid embedding format."
            )

        # Handle a single vector returned as a flat list.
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

        validated = []

        for vector in embeddings:

            if not isinstance(vector, list) or not vector:
                raise MultimodalEmbeddingError(
                    "Received an empty embedding vector."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            ):
                raise MultimodalEmbeddingError(
                    "Embedding contains invalid numerical values."
                )

            vector = [float(value) for value in vector]

            if len(vector) != self.EXPECTED_DIMENSION:
                raise MultimodalEmbeddingError(
                    f"Expected {self.EXPECTED_DIMENSION} dimensions, "
                    f"received {len(vector)}."
                )

            validated.append(vector)

        if self.embedding_dimension is None:
            self.embedding_dimension = self.EXPECTED_DIMENSION

        return validated

    # ---------------------------------------------------------
    # INTERNAL MODEL INFERENCE
    # ---------------------------------------------------------

    def _encode_query(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate query embeddings."""

        for text in texts:
            self._validate_text(text)

        with self._model_lock:

            model = self._get_model()

            with torch.inference_mode():

                embeddings = model.encode_query(
                    texts,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )

            return self._validate_embeddings(
                embeddings,
                len(texts),
            )

    def _encode_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate document embeddings."""

        for text in texts:
            self._validate_text(text)

        with self._model_lock:

            model = self._get_model()

            with torch.inference_mode():

                embeddings = model.encode_document(
                    texts,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )

            return self._validate_embeddings(
                embeddings,
                len(texts),
            )

    def _encode_images(
        self,
        image_paths: list[str | Path],
    ) -> list[list[float]]:
        """Generate image document embeddings."""

        images = []

        try:
            for image_path in image_paths:
                images.append(
                    self._load_image(image_path)
                )

            with self._model_lock:

                model = self._get_model()

                with torch.inference_mode():

                    embeddings = model.encode(
                        images,
                        batch_size=self.batch_size,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )

                return self._validate_embeddings(
                    embeddings,
                    len(images),
                )

        finally:
            for image in images:
                image.close()

    def _encode_multimodal_document(
        self,
        text: str,
        image_path: str | Path,
    ) -> list[float]:
        """Generate one combined image-text document embedding."""

        self._validate_text(text)

        image = self._load_image(image_path)

        try:
            multimodal_document = {
                "image": image,
                "text": text.strip(),
            }

            with self._model_lock:

                model = self._get_model()

                with torch.inference_mode():

                    embeddings = model.encode(
                        [multimodal_document],
                        batch_size=1,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )

                return self._validate_embeddings(
                    embeddings,
                    1,
                )[0]

        finally:
            image.close()

    # ---------------------------------------------------------
    # PUBLIC QUERY EMBEDDINGS
    # ---------------------------------------------------------

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a user query."""

        results = await asyncio.to_thread(
            self._encode_query,
            [text],
        )

        return results[0]

    async def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """Backward-compatible alias for query embedding."""

        return await self.embed_query(text)

    # ---------------------------------------------------------
    # PUBLIC DOCUMENT EMBEDDINGS
    # ---------------------------------------------------------

    async def embed_document(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for one document passage."""

        results = await asyncio.to_thread(
            self._encode_documents,
            [text],
        )

        return results[0]

    async def embed_text_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate document embeddings for a text batch."""

        if not texts:
            raise ValueError("Text batch cannot be empty.")

        return await asyncio.to_thread(
            self._encode_documents,
            texts,
        )

    # ---------------------------------------------------------
    # IMAGE EMBEDDINGS
    # ---------------------------------------------------------

    async def embed_image(
        self,
        image_path: str | Path,
    ) -> list[float]:
        """Generate an embedding for one image."""

        results = await asyncio.to_thread(
            self._encode_images,
            [image_path],
        )

        return results[0]

    async def embed_image_batch(
        self,
        image_paths: list[str | Path],
    ) -> list[list[float]]:
        """Generate embeddings for multiple images."""

        if not image_paths:
            raise ValueError(
                "Image batch cannot be empty."
            )

        return await asyncio.to_thread(
            self._encode_images,
            image_paths,
        )

    # ---------------------------------------------------------
    # COMBINED IMAGE + TEXT
    # ---------------------------------------------------------

    async def embed_multimodal_document(
        self,
        text: str,
        image_path: str | Path,
    ) -> list[float]:
        """
        Generate one embedding from an image and its text.

        Useful for pages containing charts, diagrams,
        tables, and OCR-extracted text.
        """

        return await asyncio.to_thread(
            self._encode_multimodal_document,
            text,
            image_path,
        )

    async def embed_mixed(
        self,
        texts: list[str] | None = None,
        image_paths: list[str | Path] | None = None,
    ) -> list[list[float]]:
        """
        Generate separate document embeddings.

        Result order:
            1. Text embeddings
            2. Image embeddings
        """

        texts = texts or []
        image_paths = image_paths or []

        if not texts and not image_paths:
            raise ValueError(
                "Provide at least one text or image."
            )

        results = []

        if texts:
            text_results = await self.embed_text_batch(texts)
            results.extend(text_results)

        if image_paths:
            image_results = await self.embed_image_batch(image_paths)
            results.extend(image_results)

        return results

    async def embed_text_image_pair(
        self,
        text: str,
        image_path: str | Path,
    ) -> dict[str, list[float]]:
        """
        Generate separate text and image embeddings.

        Both vectors use the same Nemotron model.
        """

        text_embedding = await self.embed_document(text)

        image_embedding = await self.embed_image(image_path)

        return {
            "text_embedding": text_embedding,
            "image_embedding": image_embedding,
        }

    # ---------------------------------------------------------
    # STATUS AND DIMENSION
    # ---------------------------------------------------------

    def get_embedding_dimension(self) -> int | None:
        """Return the actual validated embedding dimension."""

        return self.embedding_dimension

    async def health_check(self) -> dict[str, Any]:
        """Return local model status."""

        return {
            "configured": self.is_configured,
            "provider": "Local inference",
            "model": self.model_name,
            "device": self.device,
            "loaded": self.is_loaded,
            "dimension": self.embedding_dimension,
            "available": self.is_loaded,
            "message": (
                "Nemotron model loaded locally."
                if self.is_loaded
                else "Nemotron model has not been loaded yet."
            ),
        }

    # ---------------------------------------------------------
    # CLEANUP
    # ---------------------------------------------------------

    async def close(self) -> None:
        """Release model memory."""

        with self._model_lock:

            self._model = None
            self._loaded = False

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        logger.info(
            "Local Nemotron embedding service released."
        )


# ---------------------------------------------------------
# SHARED SERVICE INSTANCE
# ---------------------------------------------------------

multimodal_embedding_service = MultimodalEmbeddingService()
