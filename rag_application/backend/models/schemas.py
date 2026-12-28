
"""
Knowly - API Schemas

Pydantic models for request validation and API responses.
"""

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------
# BASE SCHEMA
# --------------------------------------------------

class BaseSchema(BaseModel):
    """Common configuration for API schemas."""

    model_config = ConfigDict(
        extra="ignore",
        str_strip_whitespace=True,
    )


# --------------------------------------------------
# QUESTION AND ANSWER
# --------------------------------------------------

class ConversationMessage(BaseSchema):
    """One message in conversation history."""

    role: str = Field(
        ...,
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
        le=20,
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
    chunk_id: Optional[str] = None
    text: Optional[str] = None
    score: Optional[float] = None


class AskResponse(BaseSchema):
    """Response returned by the /ask endpoint."""

    success: bool = True
    question: str
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    model: Optional[str] = None
    status: Optional[str] = None

    retrieval: dict[str, Any] = Field(
        default_factory=dict
    )


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

class DocumentInfo(BaseSchema):
    """Information about an uploaded document."""

    document_id: str
    filename: str
    file_type: str
    file_size: int = Field(ge=0)
    status: str
    indexing_status: str


class UploadResponse(BaseSchema):
    """Response returned after document upload."""

    success: bool = True
    message: str
    document: DocumentInfo
    ingestion: dict[str, Any] = Field(
        default_factory=dict
    )


# --------------------------------------------------
# DOCUMENT LIST
# --------------------------------------------------

class DocumentListResponse(BaseSchema):
    """Response returned by the /documents endpoint."""

    success: bool = True
    total_documents: int = Field(ge=0)
    documents: list[DocumentInfo] = Field(
        default_factory=list
    )


# --------------------------------------------------
# DELETE DOCUMENT
# --------------------------------------------------

class DeleteDocumentResponse(BaseSchema):
    """Response returned after deleting a document."""

    success: bool = True
    message: str
    document_id: str


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

class HealthResponse(BaseSchema):
    """Application health information."""

    status: str
    application: str
    vector_database: Optional[str] = None
    multimodal_collection: Optional[Any] = None
    embedding_service_configured: bool = False
    vision_service_configured: bool = False
    generation_service_configured: bool = False
    error: Optional[str] = None


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

class RootResponse(BaseSchema):
    """Welcome response from the root endpoint."""

    application: str
    version: str
    message: str
    documentation: str
    health: str
