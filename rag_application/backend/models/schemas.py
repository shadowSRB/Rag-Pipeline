
"""
Knowly - API Schemas

Pydantic models for request validation and API responses.
"""

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.utils.config import settings


# =========================================================
# BASE SCHEMA
# =========================================================

class BaseSchema(BaseModel):
    """Common configuration for API schemas."""

    model_config = ConfigDict(
        extra="ignore",
        str_strip_whitespace=True,
    )


# =========================================================
# QUESTION AND ANSWER
# =========================================================

class ConversationMessage(BaseSchema):
    """One message in conversation history."""

    role: str = Field(
        ...,
        min_length=1,
        description="Message role: user or assistant.",
    )

    content: str = Field(
        ...,
        min_length=1,
        description="Message content.",
    )


class AskRequest(BaseSchema):
    """Request body for the /ask endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Question asked by the user.",
    )

    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID to restrict retrieval.",
    )

    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=settings.MAX_TOP_K,
        description="Number of relevant chunks to retrieve.",
    )

    conversation_history: Optional[list[ConversationMessage]] = Field(
        default=None,
        description="Previous conversation messages.",
    )


class SourceReference(BaseSchema):
    """Source information used to generate an answer."""

    document_id: Optional[str] = None
    filename: Optional[str] = None
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    sheet_name: Optional[str] = None
    chunk_id: Optional[str] = None
    content_type: Optional[str] = None
    text: Optional[str] = None
    score: Optional[float] = None


class RetrievalInfo(BaseSchema):
    """Retrieval statistics returned by the API."""

    total_retrieved: int = 0
    total_results: int = 0
    collection: Optional[str] = None


class AskResponse(BaseSchema):
    """Response returned by the /ask endpoint."""

    success: bool = True
    question: str
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    model: Optional[str] = None
    status: Optional[str] = None
    retrieval: RetrievalInfo = Field(
        default_factory=RetrievalInfo
    )


# =========================================================
# DOCUMENT UPLOAD
# =========================================================

class DocumentInfo(BaseSchema):
    """Information about an uploaded document."""

    document_id: str
    filename: str
    file_type: str
    file_size: int = Field(ge=0)
    status: str
    indexing_status: str

    indexed_chunks: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    total_pages: Optional[int] = None
    error: Optional[str] = None


class UploadResponse(BaseSchema):
    """Response returned after document upload."""

    success: bool = True
    message: str
    document: DocumentInfo
    ingestion: dict[str, Any] = Field(
        default_factory=dict
    )

    document_id: Optional[str] = None
    filename: Optional[str] = None
    indexing_status: Optional[str] = None
    indexed_chunks: Optional[int] = None


# =========================================================
# DOCUMENT LIST
# =========================================================

class DocumentListResponse(BaseSchema):
    """Response returned by the /documents endpoint."""

    success: bool = True
    total_documents: int = Field(ge=0)
    documents: list[DocumentInfo] = Field(
        default_factory=list
    )


# =========================================================
# DELETE DOCUMENT
# =========================================================

class DeleteDocumentResponse(BaseSchema):
    """Response returned after deleting a document."""

    success: bool = True
    message: str
    document_id: str


# =========================================================
# HEALTH CHECK
# =========================================================

class ServiceHealth(BaseSchema):
    """Generic health information for an individual service."""

    provider: Optional[str] = None
    model: Optional[str] = None
    configured: Optional[bool] = None
    connected: Optional[bool] = None
    collection: Optional[Any] = None
    collection_info: Optional[Any] = None
    error: Optional[str] = None


class HealthResponse(BaseSchema):
    """Application health information."""

    status: str
    application: str

    vector_database: Optional[dict[str, Any]] = None
    embedding_service: Optional[dict[str, Any]] = None
    vision_service: Optional[dict[str, Any]] = None
    generation_service: Optional[dict[str, Any]] = None

    error: Optional[str] = None


# =========================================================
# ROOT ENDPOINT
# =========================================================

class RootResponse(BaseSchema):
    """Welcome response from the root endpoint."""

    application: str
    version: str
    message: str
    documentation: str
    health: str
    architecture: Optional[dict[str, str]] = None
