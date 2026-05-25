import hashlib
from datetime import datetime, timezone
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.chunking import TextChunker
from app.config import Settings, get_settings
from app.embeddings import AIProvider, get_ai_provider
from app.loaders import DocumentLoader
from app.memory import ConversationMemory
from app.rag import RAGPipelineError, RAGService
from app.schemas import (
    ChunkOut,
    DocumentOut,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
    UploadResult,
)
from app.vectorstore import VectorStore

app = FastAPI(title="RAG Gemini Chroma", version="0.1.0")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_vectorstore() -> VectorStore:
    return VectorStore()


def get_memory() -> ConversationMemory:
    return ConversationMemory()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="backend",
        timestamp=datetime.now(timezone.utc),
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_documents(
    files: list[UploadFile] = File(...),
    settings: Settings = Depends(get_settings),
    vectorstore: VectorStore = Depends(get_vectorstore),
    ai_provider: AIProvider = Depends(get_ai_provider),
) -> UploadResponse:
    loader = DocumentLoader()
    chunker = TextChunker(settings.chunk_size, settings.chunk_overlap)
    results: list[UploadResult] = []

    for upload in files:
        document_id = str(uuid4())
        filename = Path(upload.filename or "document").name
        file_type = Path(filename).suffix.lower().lstrip(".")
        target_path = settings.upload_dir / f"{document_id}_{filename}"

        content = await upload.read()
        target_path.write_bytes(content)

        try:
            file_hash = hashlib.sha256(content).hexdigest()
            if vectorstore.check_hash_exists(file_hash):
                results.append(
                    UploadResult(
                        document_id=document_id,
                        filename=filename,
                        file_type=file_type,
                        pages_or_parts=0,
                        chunks=0,
                        status="duplicate",
                    )
                )
                continue

            parts = loader.load(target_path)
            chunks = chunker.split(parts)
            upload_date = datetime.now(timezone.utc).isoformat()

            ids = [f"{document_id}_{chunk.chunk_number}" for chunk in chunks]
            texts = [chunk.text for chunk in chunks]
            metadatas = [
                {
                    "document_id": document_id,
                    "filename": filename,
                    "file_type": file_type,
                    "page": chunk.page or 0,
                    "chunk_number": chunk.chunk_number,
                    "upload_date": upload_date,
                    "stored_path": str(target_path),
                    "file_hash": file_hash,
                }
                for chunk in chunks
            ]

            embeddings = ai_provider.embed_documents(texts) if texts else []
            vectorstore.add_chunks(ids, texts, embeddings, metadatas)
            results.append(
                UploadResult(
                    document_id=document_id,
                    filename=filename,
                    file_type=file_type,
                    pages_or_parts=len(parts),
                    chunks=len(chunks),
                    status="processed",
                )
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{filename}: {exc}") from exc

    return UploadResponse(results=results)


@app.get("/documents", response_model=list[DocumentOut])
def documents(vectorstore: VectorStore = Depends(get_vectorstore)) -> list[DocumentOut]:
    return [DocumentOut(**doc) for doc in vectorstore.list_documents()]


@app.delete("/documents/{document_id}")
def delete_document(document_id: str, vectorstore: VectorStore = Depends(get_vectorstore)) -> dict:
    success = vectorstore.delete_document(document_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete document")
    return {"document_id": document_id, "deleted": True}


@app.get("/chunks", response_model=list[ChunkOut])
def chunks(
    document_id: str | None = None,
    vectorstore: VectorStore = Depends(get_vectorstore),
) -> list[ChunkOut]:
    return [ChunkOut(**chunk) for chunk in vectorstore.list_chunks(document_id=document_id)]


@app.post("/query", response_model=QueryResponse, responses={500: {"model": ErrorResponse}})
def query(
    request: QueryRequest,
) -> QueryResponse | JSONResponse:
    try:
        logger.info("query_endpoint_start session_id=%s top_k=%s", request.session_id, request.top_k)
        service = RAGService(
            ai_provider=get_ai_provider(),
            vectorstore=get_vectorstore(),
            memory=get_memory(),
        )
        payload = service.answer(request.question, request.session_id, request.top_k)
        response = QueryResponse(**payload)
        logger.info(
            "query_endpoint_response_serialized session_id=%s chunks_used=%s",
            response.session_id,
            len(response.chunks_used),
        )
        return response
    except RAGPipelineError as exc:
        logger.exception("query_endpoint_failed step=%s", exc.step)
        return JSONResponse(
            status_code=500,
            content={"error": "query_failed", "detail": exc.detail, "step": exc.step},
        )
    except Exception as exc:
        logger.exception("query_endpoint_failed step=unexpected")
        return JSONResponse(
            status_code=500,
            content={"error": "query_failed", "detail": str(exc), "step": "unexpected"},
        )


@app.delete("/memory/{session_id}")
def clear_memory(session_id: str, memory: ConversationMemory = Depends(get_memory)) -> dict:
    deleted = memory.clear(session_id)
    return {"session_id": session_id, "deleted": bool(deleted)}


@app.delete("/collection")
def clear_collection(vectorstore: VectorStore = Depends(get_vectorstore)) -> dict:
    vectorstore.reset_collection()
    return {"collection": get_settings().chroma_collection, "deleted": True}
