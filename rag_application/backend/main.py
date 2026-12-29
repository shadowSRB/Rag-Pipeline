
"""
Knowly - Main Application

FastAPI backend for the multimodal RAG document assistant.

Architecture:
    Cloudflare Workers AI BGE-M3 -> Text embeddings
    Google Gemini                -> Image understanding
    Groq                          -> Answer generation
    Zilliz Cloud                  -> Vector database

Endpoints:
    GET    /
    GET    /health
    POST   /upload
    POST   /ask
    GET    /documents
    DELETE /documents/{document_id}
"""

from __future__ import annotations

import logging
import uuid

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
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

# Session-level registry.
# This registry resets when the backend restarts.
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

    retrieval_service.set_vector_store(vector_store)

    logger.info("Vector database configured: Zilliz Cloud")
    logger.info("Embedding provider configured: Cloudflare Workers AI")
    logger.info("Vision provider configured: Google Gemini")
    logger.info("Generation provider configured: Groq")

    logger.info("Knowly backend started successfully.")

    yield

    logger.info("Shutting down Knowly backend...")

    try:
        await run_in_threadpool(vector_store.close)
    except Exception:
        logger.exception("Error closing Zilliz vector store.")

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

def get_collection_name() -> str:
    """Return the configured Zilliz collection name."""

    return settings.ZILLIZ_COLLECTION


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


def update_document_status(
    document_id: str,
    **updates,
) -> None:
    """Safely update an existing registry entry."""

    record = documents_registry.get(document_id)

    if record is not None:
        record.update(updates)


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
        "architecture": {
            "embeddings": "Cloudflare Workers AI BGE-M3",
            "vector_database": "Zilliz Cloud",
            "vision": "Google Gemini",
            "generation": "Groq",
        },
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
async def health_check():
    """Check application and service configuration."""

    health = {
        "status": "healthy",
        "application": settings.APP_NAME,
        "vector_database": {
            "provider": "Zilliz Cloud",
            "connected": False,
            "collection": get_collection_name(),
        },
        "embedding_service": {
            "provider": "Cloudflare Workers AI",
            "configured": False,
        },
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

    try:
        collection_info = await run_in_threadpool(
            vector_store.get_collection_info,
            get_collection_name(),
        )

        health["vector_database"]["connected"] = True
        health["vector_database"]["collection_info"] = (
            collection_info
            if collection_info
            else "not_created_yet"
        )

    except Exception as exc:
        logger.exception("Zilliz health check failed.")
        health["vector_database"]["error"] = str(exc)
        health["status"] = "degraded"

    try:
        embedding_status = (
            await multimodal_embedding_service.health_check()
        )

        health["embedding_service"] = embedding_status

        if not embedding_status.get("configured", False):
            health["status"] = "degraded"

    except Exception as exc:
        logger.exception("Embedding health check failed.")

        health["embedding_service"]["error"] = str(exc)
        health["status"] = "degraded"

    if not health["vision_service"]["configured"]:
        health["status"] = "degraded"

    if not health["generation_service"]["configured"]:
        health["status"] = "degraded"

    return health


# =========================================================
# UPLOAD DOCUMENT
# =========================================================

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
):
    """
    Upload, parse, embed and index a document.

    Processing:
        Upload
          -> Document parsing
          -> Table extraction
          -> Image and chart extraction
          -> Gemini visual analysis
          -> Cloudflare BGE-M3 embeddings
          -> Zilliz indexing
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    extension = validate_filename(file.filename)

    document_id = str(uuid.uuid4())

    safe_filename = f"{document_id}{extension}"
    file_path = settings.UPLOAD_DIR / safe_filename

    total_size = 0
    document_registered = False
    ingestion_started = False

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

        # STEP 2: REGISTER DOCUMENT

        document_record = {
            "document_id": document_id,
            "filename": file.filename,
            "stored_filename": safe_filename,
            "file_type": get_file_type(file.filename),
            "file_size": total_size,
            "status": "processing",
            "indexing_status": "processing",
            "indexed_chunks": 0,
            "total_chunks": 0,
            "error": None,
        }

        documents_registry[document_id] = document_record
        document_registered = True

        logger.info(
            "Document registered: %s | ID: %s",
            file.filename,
            document_id,
        )

        # STEP 3: RUN INGESTION IN A WORKER THREAD

        ingestion_started = True

        result = await run_in_threadpool(
            ingestion_service.ingest_document,
            file_path,
            document_id,
        )

        if not isinstance(result, dict):
            raise RuntimeError(
                "Ingestion service returned an invalid response."
            )

        # STEP 4: UPDATE DOCUMENT STATUS

        final_status = result.get("status", "failed")

        indexing_status = result.get(
            "indexing_status",
            "failed",
        )

        metadata = result.get("metadata", {})

        if not isinstance(metadata, dict):
            metadata = {}

        document_record.update({
            "status": final_status,
            "indexing_status": indexing_status,
            "indexed_chunks": result.get("indexed_chunks", 0),
            "total_chunks": metadata.get("total_text_chunks", 0),
            "total_pages": metadata.get("total_pages"),
            "error": (
                None
                if final_status == "success"
                else result.get("message")
            ),
        })

        logger.info(
            "Document processing finished: %s | "
            "Status: %s | Indexed chunks: %s",
            file.filename,
            indexing_status,
            result.get("indexed_chunks", 0),
        )

        # STEP 5: RETURN RESULT

        return {
            "success": final_status == "success",
            "message": result.get(
                "message",
                "Document processing completed.",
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
            update_document_status(
                document_id,
                status="failed",
                indexing_status="failed",
                error="Upload request was rejected.",
            )

        else:
            file_path.unlink(missing_ok=True)

        raise

    except Exception as exc:

        logger.exception(
            "Document upload or processing failed: %s",
            file.filename,
        )

        # If ingestion failed after indexing some batches,
        # attempt to remove any partially indexed vectors.
        if ingestion_started:

            try:
                await run_in_threadpool(
                    vector_store.delete_document,
                    document_id,
                    get_collection_name(),
                )

            except Exception:
                logger.exception(
                    "Could not clean up partially indexed vectors: %s",
                    document_id,
                )

        if document_registered:
            update_document_status(
                document_id,
                status="failed",
                indexing_status="failed",
                error=str(exc),
            )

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
          -> Cloudflare query embedding
          -> Zilliz semantic retrieval
          -> Reranking
          -> Groq answer generation
          -> Answer with sources
    """

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:

        logger.info("Received question.")

        # STEP 1: RETRIEVE RELEVANT DOCUMENT CHUNKS

        retrieval_result = await retrieval_service.search_text(
            query=question,
            top_k=request.top_k or settings.DEFAULT_TOP_K,
            document_id=request.document_id,
        )

        if not isinstance(retrieval_result, dict):
            raise RuntimeError(
                "Retrieval service returned an invalid response."
            )

        retrieved_chunks = retrieval_result.get("results", [])

        if not isinstance(retrieved_chunks, list):
            retrieved_chunks = []

        # STEP 2: GENERATE ANSWER USING GROQ

        answer_result = await generation_service.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
            conversation_history=request.conversation_history,
        )

        if not isinstance(answer_result, dict):
            raise RuntimeError(
                "Generation service returned an invalid response."
            )

        # STEP 3: RETURN ANSWER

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
                    len(retrieved_chunks),
                ),
                "total_results": retrieval_result.get(
                    "total_results",
                    len(retrieved_chunks),
                ),
                "collection": retrieval_result.get(
                    "collection",
                    get_collection_name(),
                ),
            },
        }

    except HTTPException:
        raise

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

    This does not delete the entire Zilliz collection.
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

        # STEP 1: DELETE VECTORS FROM ZILLIZ

        await run_in_threadpool(
            vector_store.delete_document,
            document_id,
            get_collection_name(),
        )

        # STEP 2: DELETE UPLOADED ORIGINAL FILE

        file_path = (
            settings.UPLOAD_DIR
            / document["stored_filename"]
        )

        file_path.unlink(missing_ok=True)

        # STEP 3: REMOVE SESSION REGISTRY ENTRY

        documents_registry.pop(document_id, None)

        logger.info("Deleted document: %s", document_id)

        return {
            "success": True,
            "message": "Document deleted successfully.",
            "document_id": document_id,
        }

    except VectorStoreError as exc:

        logger.exception("Zilliz vector deletion failed.")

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
