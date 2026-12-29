
"""
Knowly - Gemini Vision Service

Uses Google's native Gemini generateContent API.

Responsibilities:
    - Validate uploaded images.
    - Encode images as Base64.
    - Analyze images, diagrams, charts and tables.
    - Generate searchable textual descriptions.
    - Support sequential analysis of multiple images.

Architecture:
    Original Image
        |
        v
    Gemini Vision API
        |
        v
    Textual Visual Description
        |
        v
    Cloudflare BGE-M3 Embedding
        |
        v
    Zilliz Cloud Vector Database
"""

from __future__ import annotations

import asyncio
import base64
import logging

from pathlib import Path
from typing import Optional
from urllib.parse import quote

import httpx
from PIL import Image

from backend.utils.config import settings


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# CUSTOM EXCEPTION
# ---------------------------------------------------------

class VisionServiceError(Exception):
    """Raised when Gemini image analysis fails."""


# ---------------------------------------------------------
# VISION SERVICE
# ---------------------------------------------------------

class VisionService:
    """Analyze images using Google's Gemini API."""

    SUPPORTED_FORMATS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    MIME_TYPES = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
    }

    DEFAULT_PROMPT = """
Analyze this image carefully and accurately.

Identify and describe:

1. Main subject and purpose of the image.
2. Visible objects, components and labels.
3. Text appearing in the image.
4. Diagrams, flowcharts and their relationships.
5. Charts, axes, legends, values and trends.
6. Tables, column headings, rows and important values.
7. Equations, formulas and technical annotations.
8. Connections between different visual elements.

For charts:
- Identify the chart type when possible.
- Explain the axes and units.
- Describe visible trends.
- Include numerical values only when readable.

For tables:
- Preserve the original headings.
- Extract readable rows and columns.
- Do not invent missing cells.

For diagrams:
- Explain the components.
- Describe their connections and direction of flow.
- Preserve labels and technical terminology.

IMPORTANT:
- Do not invent missing information.
- Do not guess unreadable values.
- Clearly identify uncertain or unreadable content.
- Preserve technical terms and numerical values.
- Return a structured, detailed textual description.
"""

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        """Initialize Gemini Vision Service."""

        self.api_url = (
            api_url or settings.VISION_API_URL
        ).strip().rstrip("/")

        self.api_key = (
            api_key or settings.VISION_API_KEY
        ).strip()

        self.model = (
            model or settings.VISION_MODEL
        ).strip()

        self.timeout = (
            timeout
            if timeout is not None
            else settings.VISION_TIMEOUT
        )

        self.max_image_size = (
            settings.VISION_MAX_IMAGE_SIZE_MB
            * 1024
            * 1024
        )

    # =====================================================
    # CONFIGURATION
    # =====================================================

    @property
    def is_configured(self) -> bool:
        """Check whether Gemini configuration is available."""

        return bool(
            self.api_url
            and self.api_key
            and self.model
        )

    def _get_endpoint(self) -> str:
        """Build the Gemini generateContent endpoint."""

        base_url = self.api_url

        old_suffix = "/openai/chat/completions"

        if base_url.endswith(old_suffix):
            base_url = base_url[:-len(old_suffix)]

        if base_url.endswith("/v1beta/models"):

            return (
                f"{base_url}/"
                f"{quote(self.model, safe='')}"
                ":generateContent"
            )

        if base_url.endswith("/v1beta"):

            return (
                f"{base_url}/models/"
                f"{quote(self.model, safe='')}"
                ":generateContent"
            )

        if ":generateContent" in base_url:
            return base_url

        raise VisionServiceError(
            "Invalid VISION_API_URL. Expected the Gemini "
            "v1beta API base URL or a generateContent endpoint."
        )

    # =====================================================
    # IMAGE VALIDATION
    # =====================================================

    def _validate_image(
        self,
        image_path: str | Path,
    ) -> Path:
        """Validate image path, extension, size and content."""

        path = Path(image_path)

        if not path.exists():
            raise VisionServiceError(
                f"Image not found: {path}"
            )

        if not path.is_file():
            raise VisionServiceError(
                "Image path must point to a file."
            )

        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise VisionServiceError(
                f"Unsupported image format: {path.suffix}"
            )

        size = path.stat().st_size

        if size == 0:
            raise VisionServiceError(
                "Image file is empty."
            )

        if size > self.max_image_size:
            limit_mb = settings.VISION_MAX_IMAGE_SIZE_MB

            raise VisionServiceError(
                f"Image exceeds the configured "
                f"{limit_mb} MB size limit."
            )

        try:
            with Image.open(path) as image:

                image.verify()

            # Reopen after verify() to inspect actual format.
            with Image.open(path) as image:

                if image.format not in self.MIME_TYPES:
                    raise VisionServiceError(
                        f"Unsupported actual image format: "
                        f"{image.format}"
                    )

        except VisionServiceError:
            raise

        except Exception as exc:
            raise VisionServiceError(
                f"Invalid or corrupted image: {exc}"
            ) from exc

        return path

    # =====================================================
    # IMAGE ENCODING
    # =====================================================

    @staticmethod
    def _encode_image(
        path: Path,
    ) -> tuple[str, str]:
        """Encode an image as Base64 and determine its MIME type."""

        try:
            image_bytes = path.read_bytes()

            encoded_image = base64.b64encode(
                image_bytes
            ).decode("utf-8")

            with Image.open(path) as image:
                image_format = image.format

            mime_type = VisionService.MIME_TYPES.get(
                image_format
            )

            if not mime_type:
                raise VisionServiceError(
                    "Could not determine a supported image MIME type."
                )

            return encoded_image, mime_type

        except VisionServiceError:
            raise

        except Exception as exc:
            raise VisionServiceError(
                f"Could not encode image: {exc}"
            ) from exc

    # =====================================================
    # RESPONSE PARSING
    # =====================================================

    @staticmethod
    def _parse_response(
        result: dict,
    ) -> str:
        """Extract generated text from Gemini response."""

        if not isinstance(result, dict):
            raise VisionServiceError(
                "Gemini returned an invalid response."
            )

        candidates = result.get("candidates", [])

        if not candidates:

            feedback = result.get("promptFeedback", {})

            block_reason = feedback.get(
                "blockReason",
                "Unknown reason",
            )

            raise VisionServiceError(
                "Gemini returned no response candidates. "
                f"Reason: {block_reason}"
            )

        content = candidates[0].get("content", {})

        parts = content.get("parts", [])

        text_parts = [
            part["text"]
            for part in parts
            if (
                isinstance(part, dict)
                and isinstance(part.get("text"), str)
            )
        ]

        analysis = "\n".join(text_parts).strip()

        if not analysis:
            raise VisionServiceError(
                "Gemini returned an empty image analysis."
            )

        return analysis

    # =====================================================
    # GEMINI IMAGE ANALYSIS
    # =====================================================

    async def analyze_image(
        self,
        image_path: str | Path,
        prompt: Optional[str] = None,
        detail: str = "high",
    ) -> str:
        """
        Analyze an image using Gemini.

        Returns a textual description suitable for
        downstream text embedding and retrieval.

        The detail argument is retained for compatibility
        with existing callers.
        """

        if not self.is_configured:
            raise VisionServiceError(
                "Gemini Vision Service is not configured. "
                "Check VISION_API_URL, VISION_API_KEY and "
                "VISION_MODEL in your .env file."
            )

        if detail not in {"low", "high", "auto"}:
            raise VisionServiceError(
                "Detail must be low, high or auto."
            )

        path = self._validate_image(image_path)

        encoded_image, mime_type = await asyncio.to_thread(
            self._encode_image,
            path,
        )

        instruction = (
            prompt.strip()
            if prompt and prompt.strip()
            else self.DEFAULT_PROMPT
        )

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": instruction,
                        },
                        {
                            "inlineData": {
                                "mimeType": mime_type,
                                "data": encoded_image,
                            },
                        },
                    ],
                },
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 2048,
            },
        }

        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        endpoint = self._get_endpoint()

        try:
            # Create and close the client inside each request.
            # This avoids reusing an async client across
            # different asyncio event loops.

            timeout = httpx.Timeout(self.timeout)

            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
            ) as client:

                response = await client.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                )

                response.raise_for_status()

                result = response.json()

            analysis = self._parse_response(result)

            logger.info(
                "Gemini image analysis completed: %s",
                path.name,
            )

            return analysis

        except httpx.TimeoutException as exc:
            raise VisionServiceError(
                "Gemini image analysis request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:

            try:
                error_data = exc.response.json()

                error_message = error_data.get(
                    "error",
                    {},
                ).get(
                    "message",
                    exc.response.text[:1000],
                )

            except Exception:
                error_message = exc.response.text[:1000]

            logger.error(
                "Gemini API HTTP error %s: %s",
                exc.response.status_code,
                error_message,
            )

            raise VisionServiceError(
                f"Gemini API returned HTTP "
                f"{exc.response.status_code}: {error_message}"
            ) from exc

        except httpx.RequestError as exc:

            logger.error(
                "Gemini connection failed for %s: %s",
                path.name,
                exc,
            )

            raise VisionServiceError(
                f"Could not connect to Gemini API: {exc}"
            ) from exc

        except VisionServiceError:
            raise

        except Exception as exc:

            logger.exception(
                "Unexpected Gemini image analysis failure: %s",
                path.name,
            )

            raise VisionServiceError(
                f"Image analysis failed: {exc}"
            ) from exc

    # =====================================================
    # MULTIPLE IMAGE ANALYSIS
    # =====================================================

    async def analyze_multiple_images(
        self,
        image_paths: list[str | Path],
        prompt: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Analyze multiple images sequentially."""

        results: list[dict[str, str]] = []

        for image_path in image_paths:

            path = Path(image_path)

            try:
                description = await self.analyze_image(
                    image_path=path,
                    prompt=prompt,
                )

                results.append(
                    {
                        "image": str(path),
                        "description": description,
                        "status": "success",
                    }
                )

            except VisionServiceError as exc:

                logger.warning(
                    "Gemini could not analyze %s: %s",
                    path.name,
                    exc,
                )

                results.append(
                    {
                        "image": str(path),
                        "description": "",
                        "status": "failed",
                        "error": str(exc),
                    }
                )

        return results

    # =====================================================
    # HEALTH CHECK
    # =====================================================

    def health_check(self) -> dict:
        """Return Gemini service configuration status."""

        return {
            "provider": "Google Gemini",
            "model": self.model,
            "configured": self.is_configured,
            "endpoint": (
                self._get_endpoint()
                if self.is_configured
                else None
            ),
            "http_client_strategy": "per-request",
            "max_image_size_mb": (
                settings.VISION_MAX_IMAGE_SIZE_MB
            ),
        }

    # =====================================================
    # LIFECYCLE COMPATIBILITY
    # =====================================================

    async def start(self) -> None:
        """Initialize service lifecycle."""

        logger.info(
            "Gemini Vision Service initialized: %s",
            self.model,
        )

    async def close(self) -> None:
        """Close service lifecycle."""

        # No persistent HTTP client exists.
        # Each request closes its own client.

        logger.info(
            "Gemini Vision Service shutdown complete."
        )


# ---------------------------------------------------------
# SHARED SERVICE INSTANCE
# ---------------------------------------------------------

vision_service = VisionService()
