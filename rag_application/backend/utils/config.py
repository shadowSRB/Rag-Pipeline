
"""
Knowly - Application Configuration

Centralized environment settings for the backend.

AI Architecture:
    - Cloudflare Workers AI BGE-M3: Text embeddings.
    - Google Gemini: Image and visual understanding.
    - Groq: Answer generation.
    - Zilliz Cloud: Vector database.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# ---------------------------------------------------------
# PROJECT ROOT
# ---------------------------------------------------------

# Project root: rag_application/
BASE_DIR = Path(__file__).resolve().parents[2]

# Load environment variables from project root.
load_dotenv(BASE_DIR / ".env")


# ---------------------------------------------------------
# APPLICATION SETTINGS
# ---------------------------------------------------------

class Settings:
    """Centralized application configuration."""

    # Application
    APP_NAME: str = os.getenv("APP_NAME", "Knowly")
    APP_VERSION: str = os.getenv("APP_VERSION", "1.0.0")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # Server
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))

    # -----------------------------------------------------
    # STORAGE PATHS
    # -----------------------------------------------------

    DATA_DIR: Path = BASE_DIR / "data"

    UPLOAD_DIR: Path = DATA_DIR / "uploads"

    EXTRACTED_IMAGES_DIR: Path = (
        DATA_DIR / "extracted_images"
    )

    EXTRACTED_TABLES_DIR: Path = (
        DATA_DIR / "extracted_tables"
    )

    # -----------------------------------------------------
    # UPLOAD CONFIGURATION
    # -----------------------------------------------------

    MAX_UPLOAD_SIZE_MB: int = int(
        os.getenv("MAX_UPLOAD_SIZE_MB", "50")
    )

    MAX_UPLOAD_SIZE_BYTES: int = (
        MAX_UPLOAD_SIZE_MB * 1024 * 1024
    )

    ALLOWED_EXTENSIONS: set[str] = {
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".csv",
        ".txt",
        ".md",
        ".markdown",
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    # -----------------------------------------------------
    # GROQ - ANSWER GENERATION
    # -----------------------------------------------------

    GROQ_API_KEY: str = os.getenv(
        "GROQ_API_KEY",
        "",
    )

    GROQ_MODEL: str = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b",
    )

    GROQ_API_URL: str = (
        "https://api.groq.com/openai/v1/chat/completions"
    )

    # -----------------------------------------------------
    # CLOUDFLARE WORKERS AI - TEXT EMBEDDINGS
    # -----------------------------------------------------

    MULTIMODAL_PROVIDER: str = os.getenv(
        "MULTIMODAL_PROVIDER",
        "cloudflare",
    ).lower()

    MULTIMODAL_API_URL: str = os.getenv(
        "MULTIMODAL_API_URL",
        "",
    ).strip()

    MULTIMODAL_API_KEY: str = os.getenv(
        "MULTIMODAL_API_KEY",
        "",
    ).strip()

    MULTIMODAL_MODEL: str = os.getenv(
        "MULTIMODAL_MODEL",
        "@cf/baai/bge-m3",
    ).strip()

    MULTIMODAL_EMBEDDING_DIMENSION: int = int(
        os.getenv(
            "MULTIMODAL_EMBEDDING_DIMENSION",
            "1024",
        )
    )

    # -----------------------------------------------------
    # ZILLIZ CLOUD - VECTOR DATABASE
    # -----------------------------------------------------

    ZILLIZ_URI: str = os.getenv(
        "ZILLIZ_URI",
        "",
    ).strip()

    ZILLIZ_USER: str = os.getenv(
        "ZILLIZ_USER",
        "",
    ).strip()

    ZILLIZ_PASSWORD: str = os.getenv(
        "ZILLIZ_PASSWORD",
        "",
    )

    ZILLIZ_TOKEN: str = os.getenv(
        "ZILLIZ_TOKEN",
        "",
    ).strip()

    ZILLIZ_COLLECTION: str = os.getenv(
        "ZILLIZ_COLLECTION",
        "knowly_documents",
    ).strip()

    ZILLIZ_VECTOR_DIMENSION: int = int(
        os.getenv(
            "ZILLIZ_VECTOR_DIMENSION",
            "1024",
        )
    )

    # -----------------------------------------------------
    # GOOGLE GEMINI - VISION
    # -----------------------------------------------------

    VISION_API_URL: str = os.getenv(
        "VISION_API_URL",
        "https://generativelanguage.googleapis.com/v1beta",
    )

    VISION_API_KEY: str = os.getenv(
        "VISION_API_KEY",
        "",
    )

    VISION_MODEL: str = os.getenv(
        "VISION_MODEL",
        "gemini-3.8-flash",
    )

    VISION_TIMEOUT: int = int(
        os.getenv("VISION_TIMEOUT", "120")
    )

    VISION_MAX_IMAGE_SIZE_MB: int = int(
        os.getenv("VISION_MAX_IMAGE_SIZE_MB", "10")
    )

    # -----------------------------------------------------
    # RETRIEVAL
    # -----------------------------------------------------

    DEFAULT_TOP_K: int = int(
        os.getenv("DEFAULT_TOP_K", "5")
    )

    MAX_TOP_K: int = int(
        os.getenv("MAX_TOP_K", "20")
    )

    # -----------------------------------------------------
    # DOCUMENT CHUNKING
    # -----------------------------------------------------

    CHUNK_SIZE: int = int(
        os.getenv("CHUNK_SIZE", "1000")
    )

    CHUNK_OVERLAP: int = int(
        os.getenv("CHUNK_OVERLAP", "150")
    )

    # -----------------------------------------------------
    # CORS
    # -----------------------------------------------------

    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5500,http://127.0.0.1:5500",
        ).split(",")
        if origin.strip()
    ]

    # -----------------------------------------------------
    # DIRECTORY INITIALIZATION
    # -----------------------------------------------------

    @classmethod
    def create_directories(cls) -> None:
        """Create required application directories."""

        directories = [
            cls.DATA_DIR,
            cls.UPLOAD_DIR,
            cls.EXTRACTED_IMAGES_DIR,
            cls.EXTRACTED_TABLES_DIR,
        ]

        for directory in directories:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

    # -----------------------------------------------------
    # CONFIGURATION VALIDATION
    # -----------------------------------------------------

    @classmethod
    def validate(cls) -> None:
        """Validate application configuration."""

        # Server validation

        if not 1 <= cls.PORT <= 65535:
            raise ValueError(
                "PORT must be between 1 and 65535."
            )

        # Upload validation

        if cls.MAX_UPLOAD_SIZE_MB <= 0:
            raise ValueError(
                "MAX_UPLOAD_SIZE_MB must be positive."
            )

        # Retrieval validation

        if cls.DEFAULT_TOP_K <= 0:
            raise ValueError(
                "DEFAULT_TOP_K must be positive."
            )

        if cls.MAX_TOP_K < cls.DEFAULT_TOP_K:
            raise ValueError(
                "MAX_TOP_K cannot be smaller than DEFAULT_TOP_K."
            )

        # Chunking validation

        if cls.CHUNK_SIZE <= 0:
            raise ValueError(
                "CHUNK_SIZE must be positive."
            )

        if cls.CHUNK_OVERLAP < 0:
            raise ValueError(
                "CHUNK_OVERLAP cannot be negative."
            )

        if cls.CHUNK_OVERLAP >= cls.CHUNK_SIZE:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
            )

        # Embedding provider validation

        if cls.MULTIMODAL_PROVIDER != "cloudflare":
            raise ValueError(
                "MULTIMODAL_PROVIDER must be cloudflare."
            )

        if not cls.MULTIMODAL_MODEL:
            raise ValueError(
                "MULTIMODAL_MODEL cannot be empty."
            )

        if cls.MULTIMODAL_EMBEDDING_DIMENSION != 1024:
            raise ValueError(
                "BGE-M3 embedding dimension must be 1024."
            )

        # Zilliz validation

        if not cls.ZILLIZ_COLLECTION:
            raise ValueError(
                "ZILLIZ_COLLECTION cannot be empty."
            )

        if cls.ZILLIZ_VECTOR_DIMENSION != (
            cls.MULTIMODAL_EMBEDDING_DIMENSION
        ):
            raise ValueError(
                "Zilliz vector dimension must match "
                "the Cloudflare embedding dimension."
            )

        # Vision validation

        if cls.VISION_TIMEOUT <= 0:
            raise ValueError(
                "VISION_TIMEOUT must be positive."
            )

        if cls.VISION_MAX_IMAGE_SIZE_MB <= 0:
            raise ValueError(
                "VISION_MAX_IMAGE_SIZE_MB must be positive."
            )


# ---------------------------------------------------------
# SHARED SETTINGS INSTANCE
# ---------------------------------------------------------

settings = Settings()

# Validate configuration.
settings.validate()

# Create required directories.
settings.create_directories()
