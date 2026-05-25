from collections import defaultdict
import logging
from typing import Any

import chromadb

from app.config import get_settings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self):
        self.settings = get_settings()
        self.client = chromadb.HttpClient(
            host=self.settings.chroma_host,
            port=self.settings.chroma_port,
        )
        self.collection = self.client.get_or_create_collection(
            name=self.settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(self, embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        logger.info(
            "vectorstore_chroma_query_start collection=%s top_k=%s embedding_dimensions=%s",
            self.settings.chroma_collection,
            top_k,
            len(embedding),
        )
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        rows: list[dict[str, Any]] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for idx, chunk_id in enumerate(ids):
            rows.append(
                {
                    "id": chunk_id,
                    "text": docs[idx],
                    "metadata": metadatas[idx],
                    "distance": distances[idx],
                }
            )
        logger.info(
            "vectorstore_chroma_query_done collection=%s chunks_recovered=%s top_k=%s",
            self.settings.chroma_collection,
            len(rows),
            top_k,
        )
        return rows

    def list_chunks(self, document_id: str | None = None) -> list[dict[str, Any]]:
        where = {"document_id": document_id} if document_id else None
        result = self.collection.get(where=where, include=["documents", "metadatas"])
        chunks = []
        for idx, chunk_id in enumerate(result.get("ids", [])):
            metadata = result.get("metadatas", [])[idx] or {}
            chunks.append(
                {
                    "id": chunk_id,
                    "document_id": metadata.get("document_id", ""),
                    "text": result.get("documents", [])[idx],
                    "metadata": metadata,
                }
            )
        return sorted(
            chunks,
            key=lambda x: (x["metadata"].get("filename", ""), x["metadata"].get("chunk_number", 0)),
        )

    def list_documents(self) -> list[dict[str, Any]]:
        result = self.collection.get(include=["metadatas"])
        grouped: dict[str, dict[str, Any]] = defaultdict(lambda: {"chunks": 0})
        for metadata in result.get("metadatas", []):
            if not metadata:
                continue
            document_id = metadata.get("document_id")
            row = grouped[document_id]
            row.update(
                {
                    "document_id": document_id,
                    "filename": metadata.get("filename", ""),
                    "file_type": metadata.get("file_type", ""),
                    "upload_date": metadata.get("upload_date", ""),
                }
            )
            row["chunks"] += 1
        return sorted(grouped.values(), key=lambda x: x.get("upload_date", ""), reverse=True)

    def check_hash_exists(self, file_hash: str) -> bool:
        result = self.collection.get(where={"file_hash": file_hash}, limit=1, include=[])
        return len(result.get("ids", [])) > 0

    def delete_document(self, document_id: str) -> bool:
        try:
            self.collection.delete(where={"document_id": document_id})
            return True
        except Exception as exc:
            logger.error("Failed to delete document %s: %s", document_id, exc)
            return False

    def reset_collection(self) -> None:
        try:
            self.client.delete_collection(self.settings.chroma_collection)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
