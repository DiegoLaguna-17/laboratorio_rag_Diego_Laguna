from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    filename: str
    file_type: str
    page: int | None = None
    chunk_number: int
    upload_date: str


class ChunkOut(BaseModel):
    id: str
    document_id: str
    text: str
    metadata: dict[str, Any]


class DocumentOut(BaseModel):
    document_id: str
    filename: str
    file_type: str
    upload_date: str
    chunks: int


class UploadResult(BaseModel):
    document_id: str
    filename: str
    file_type: str
    pages_or_parts: int
    chunks: int
    status: str


class UploadResponse(BaseModel):
    results: list[UploadResult]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str = Field(default="default")
    top_k: int = Field(default=4, ge=1, le=20)


class SourceChunk(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None = None


class QueryResponse(BaseModel):
    answer: str
    chunks_used: list[SourceChunk]
    sources: list[dict[str, Any]]
    session_id: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    step: str


class HealthResponse(BaseModel):
    status: str
    service: str
    timestamp: datetime
