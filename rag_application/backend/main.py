
"""
Knowly - Main Application

FastAPI backend for the multimodal RAG document assistant.

Services:
- NVIDIA Nemotron: Local multimodal embeddings
- Google Gemini: Image understanding
- Groq: Answer generation
- Qdrant: Local vector database

Endpoints:
GET    /
GET    /health
POST   /upload
POST   /ask
GET    /documents
DELETE /documents/{document_id}
"""

import logging
import uuid

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.utils.config import settings

from backend.services.ingestion import ingestion_service
from backend.services.retrieval import retrieval_service
from backend.services.generation import generation_service

from backend.services.vector_store import (
    vector_store,
    VectorStoreError,
)

from backend.services.vision_service import vision_service

from backend.services.multimodal_embeddings import (
    multimodal_embedding_service,
)


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("knowly")


# =========================================================
# APPLICATION STATE
# =========================================================

# In-memory registry for documents uploaded during this session.
documents_registry: dict[str, dict] = {}


# =========================================================
# REQUEST SCHEMAS
# =========================================================

class AskRequest(BaseModel):
    """Request body for asking questions."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=5000,
    )

    document_id: Optional[str] = None

    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=settings.MAX_TOP_K,
    )

    conversation_history: Optional[list[dict[str, str]]] = None


# =========================================================
# APPLICATION LIFESPAN
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and close application services."""

    logger.info("Starting Knowly backend...")

    settings.validate()
    settings.create_directories()

    if hasattr(retrieval_service, "set_vector_store"):
        retrieval_service.set_vector_store(vector_store)

    logger.info("Knowly backend started successfully.")

    yield

    logger.info("Shutting down Knowly backend...")

    try:
        vector_store.close()
    except Exception:
        logger.exception("Error closing vector store.")

    try:
        await vision_service.close()
    except Exception:
        logger.exception("Error closing vision service.")

    try:
        await multimodal_embedding_service.close()
    except Exception:
        logger.exception("Error closing embedding service.")

    logger.info("Knowly backend stopped.")


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title=settings.APP_NAME,
    description="Knowly - Multimodal RAG Document Assistant",
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
    lifespan=lifespan,
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_file_type(filename: str) -> str:
    """Return file extension without the dot."""

    return Path(filename).suffix.lower().replace(".", "")


def validate_filename(filename: Optional[str]) -> str:
    """Validate uploaded filename and extension."""

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    extension = Path(filename).suffix.lower()

    if extension not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {extension}",
        )

    return extension


# =========================================================
# ROOT ENDPOINT
# =========================================================

@app.get("/")
async def root():
    """API welcome endpoint."""

    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "message": "Knowly API is running.",
        "documentation": "/docs",
        "health": "/health",
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
async def health_check():
    """Check application and service configuration."""

    try:
        collection_info = await run_in_threadpool(
            vector_store.get_collection_info,
            vector_store.MULTIMODAL_COLLECTION,
        )

        embedding_status = (
            await multimodal_embedding_service.health_check()
        )

        return {
            "status": "healthy",
            "application": settings.APP_NAME,
            "vector_database": "connected",
            "multimodal_collection": (
                collection_info
                if collection_info
                else "not_created_yet"
            ),
            "embedding_service": embedding_status,
            "vision_service": {
                "provider": "Google Gemini",
                "model": settings.VISION_MODEL,
                "configured": bool(
                    settings.VISION_API_URL
                    and settings.VISION_API_KEY
                    and settings.VISION_MODEL
                ),
            },
            "generation_service": {
                "provider": "Groq",
                "model": settings.GROQ_MODEL,
                "configured": bool(settings.GROQ_API_KEY),
            },
        }

    except Exception as exc:
        logger.exception("Health check failed.")

        return {
            "status": "degraded",
            "application": settings.APP_NAME,
            "error": str(exc),
        }


# =========================================================
# UPLOAD DOCUMENT
# =========================================================

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
):
    """
    Upload, parse, embed, and index a document.

    The document is registered immediately after saving.
    Its status is updated as ingestion progresses.
    """

    extension = validate_filename(file.filename)

    document_id = str(uuid.uuid4())
    safe_filename = f"{document_id}{extension}"
    file_path = settings.UPLOAD_DIR / safe_filename

    total_size = 0
    document_registered = False

    try:
        # STEP 1: SAVE UPLOADED FILE

        with file_path.open("wb") as destination:

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > settings.MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "File exceeds the maximum upload "
                            f"limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
                        ),
                    )

                destination.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        # STEP 2: REGISTER DOCUMENT IMMEDIATELY

        document_record = {
            "document_id": document_id,
            "filename": file.filename,
            "stored_filename": safe_filename,
            "file_type": get_file_type(file.filename),
            "file_size": total_size,
            "status": "processing",
            "indexing_status": "processing",
            "indexed_chunks": 0,
            "error": None,
        }

        documents_registry[document_id] = document_record
        document_registered = True

        logger.info(
            "Document registered: %s | ID: %s",
            file.filename,
            document_id,
        )

        logger.info(
            "Processing uploaded document: %s",
            file.filename,
        )

        # STEP 3: RUN DOCUMENT INGESTION

        result = await run_in_threadpool(
            ingestion_service.ingest_document,
            file_path,
            document_id,
        )

        # STEP 4: UPDATE DOCUMENT STATUS

        final_status = result.get("status", "success")
        indexing_status = result.get(
            "indexing_status",
            "pending",
        )

        document_record.update({
            "status": final_status,
            "indexing_status": indexing_status,
            "indexed_chunks": result.get("indexed_chunks", 0),
            "total_chunks": result.get(
                "metadata", {}
            ).get("total_chunks", 0),
            "total_pages": result.get(
                "metadata", {}
            ).get("total_pages"),
            "error": None,
        })

        logger.info(
            "Document processing finished: %s | Status: %s | "
            "Indexed chunks: %s",
            file.filename,
            indexing_status,
            result.get("indexed_chunks", 0),
        )

        # STEP 5: RETURN RESULT

        return {
            "success": True,
            "message": result.get(
                "message",
                "Document uploaded and processed successfully.",
            ),
            "document": {
                "document_id": document_id,
                "filename": file.filename,
                "file_type": get_file_type(file.filename),
                "file_size": total_size,
                "status": final_status,
                "indexing_status": indexing_status,
                "indexed_chunks": result.get("indexed_chunks", 0),
            },
            "ingestion": result,
            "document_id": document_id,
            "filename": file.filename,
            "indexing_status": indexing_status,
            "indexed_chunks": result.get("indexed_chunks", 0),
        }

    except HTTPException:
        if document_registered:
            documents_registry[document_id].update({
                "status": "failed",
                "indexing_status": "failed",
                "error": "Upload request was rejected.",
            })
        else:
            file_path.unlink(missing_ok=True)

        raise

    except Exception as exc:
        logger.exception(
            "Document upload or processing failed: %s",
            file.filename,
        )

        if document_registered:
            documents_registry[document_id].update({
                "status": "failed",
                "indexing_status": "failed",
                "error": str(exc),
            })
        else:
            file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()


# =========================================================
# ASK QUESTION
# =========================================================

@app.post("/ask")
async def ask_question(request: AskRequest):
    """
    Ask a question about uploaded documents.

    Flow:
        Question
          -> Query embedding
          -> Qdrant retrieval
          -> Reranking
          -> Groq generation
          -> Answer with sources
    """

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:
        logger.info("Received question: %s", question)

        retrieval_result = await retrieval_service.search_text(
            query=question,
            top_k=request.top_k or settings.DEFAULT_TOP_K,
            document_id=request.document_id,
        )

        retrieved_chunks = retrieval_result.get("results", [])

        answer_result = await generation_service.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
            conversation_history=request.conversation_history,
        )

        return {
            "success": True,
            "question": question,
            "answer": answer_result.get("answer", ""),
            "sources": answer_result.get("sources", []),
            "model": answer_result.get("model"),
            "status": answer_result.get("status"),
            "retrieval": {
                "total_retrieved": retrieval_result.get(
                    "total_retrieved",
                    0,
                ),
                "total_results": retrieval_result.get(
                    "total_results",
                    len(retrieved_chunks),
                ),
            },
        }

    except Exception as exc:
        logger.exception("Question answering failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Could not answer question: {str(exc)}",
        ) from exc


# =========================================================
# LIST DOCUMENTS
# =========================================================

@app.get("/documents")
async def list_documents():
    """List documents uploaded during this application session."""

    documents = list(documents_registry.values())

    return {
        "success": True,
        "total_documents": len(documents),
        "documents": documents,
    }


# =========================================================
# DELETE DOCUMENT
# =========================================================

@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """
    Delete a document's vectors and uploaded original file.

    This does not delete the entire Qdrant collection.
    """

    document = documents_registry.get(document_id)

    if not document:
        raise HTTPException(
            status_code=404,
            detail="Document not found in the current session.",
        )

    if document.get("indexing_status") == "processing":
        raise HTTPException(
            status_code=409,
            detail="Cannot delete a document while it is processing.",
        )

    try:
        # Delete vectors from Qdrant.

        await run_in_threadpool(
            vector_store.delete_document,
            document_id,
            vector_store.MULTIMODAL_COLLECTION,
        )

        # Delete uploaded original file.

        file_path = (
            settings.UPLOAD_DIR
            / document["stored_filename"]
        )

        file_path.unlink(missing_ok=True)

        documents_registry.pop(document_id, None)

        logger.info(
            "Deleted document: %s",
            document_id,
        )

        return {
            "success": True,
            "message": "Document deleted successfully.",
            "document_id": document_id,
        }

    except VectorStoreError as exc:
        logger.exception("Vector deletion failed.")

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Document deletion failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Could not delete document: {str(exc)}",
        ) from exc


# =========================================================
# RUN APPLICATION DIRECTLY
# =========================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
