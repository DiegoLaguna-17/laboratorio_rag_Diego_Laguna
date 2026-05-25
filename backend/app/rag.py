import logging

from app.embeddings import AIProvider
from app.memory import ConversationMemory
from app.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class RAGPipelineError(Exception):
    def __init__(self, step: str, detail: str):
        self.step = step
        self.detail = detail
        super().__init__(f"{step}: {detail}")


class RAGService:
    def __init__(self, ai_provider: AIProvider, vectorstore: VectorStore, memory: ConversationMemory):
        self.ai_provider = ai_provider
        self.vectorstore = vectorstore
        self.memory = memory

    def answer(self, question: str, session_id: str, top_k: int) -> dict:
        try:
            logger.info("rag_query_start session_id=%s top_k=%s question_size=%s", session_id, top_k, len(question))
            query_embedding = self.ai_provider.embed_query(question)
        except Exception as exc:
            logger.exception("rag_query_failed step=embedding_query")
            raise RAGPipelineError("embedding_query", str(exc)) from exc

        try:
            logger.info("chroma_search_start top_k=%s embedding_dimensions=%s", top_k, len(query_embedding))
            chunks = self.vectorstore.search(query_embedding, top_k=top_k)
            logger.info("chroma_search_done top_k=%s chunks_recovered=%s", top_k, len(chunks))
        except Exception as exc:
            logger.exception("rag_query_failed step=chroma_search")
            raise RAGPipelineError("chroma_search", str(exc)) from exc

        try:
            logger.info("redis_history_start session_id=%s", session_id)
            history = self.memory.get_history(session_id)
            logger.info("redis_history_done session_id=%s messages=%s", session_id, len(history))
        except Exception as exc:
            logger.exception("rag_query_failed step=redis_history")
            raise RAGPipelineError("redis_history", str(exc)) from exc

        try:
            prompt = self._build_prompt(question, chunks, history)
            logger.info("prompt_built prompt_size=%s chunks_recovered=%s top_k=%s", len(prompt), len(chunks), top_k)
        except Exception as exc:
            logger.exception("rag_query_failed step=prompt_build")
            raise RAGPipelineError("prompt_build", str(exc)) from exc

        try:
            answer = str(self.ai_provider.generate_answer(prompt))
            logger.info("gemini_chat_done answer_size=%s", len(answer))
        except Exception as exc:
            logger.exception("rag_query_failed step=gemini_chat")
            raise RAGPipelineError("gemini_chat", str(exc)) from exc

        try:
            self.memory.add_message(session_id, "user", question)
            self.memory.add_message(session_id, "assistant", answer)
            logger.info("redis_memory_saved session_id=%s", session_id)
        except Exception as exc:
            logger.exception("rag_query_failed step=redis_save")
            raise RAGPipelineError("redis_save", str(exc)) from exc

        try:
            response = {
                "answer": answer,
                "chunks_used": chunks,
                "sources": self._sources_from_chunks(chunks),
                "session_id": session_id,
            }
            logger.info(
                "rag_response_serialization_ready session_id=%s chunks_used=%s sources=%s",
                session_id,
                len(response["chunks_used"]),
                len(response["sources"]),
            )
            return response
        except Exception as exc:
            logger.exception("rag_query_failed step=response_serialization")
            raise RAGPipelineError("response_serialization", str(exc)) from exc

    def _build_prompt(self, question: str, chunks: list[dict], history: list[dict]) -> str:
        context = "\n\n".join(
            [
                f"[Fuente {idx + 1}] {chunk['metadata'].get('filename')} "
                f"pagina={chunk['metadata'].get('page')} chunk={chunk['metadata'].get('chunk_number')}\n"
                f"{chunk['text']}"
                for idx, chunk in enumerate(chunks)
            ]
        )
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history])
        return f"""
Eres un asistente RAG. Responde en espanol usando solamente el contexto recuperado.
Si la respuesta no esta en el contexto, dilo claramente y sugiere que se carguen mas documentos.

Historial reciente:
{history_text}

Contexto:
{context}

Pregunta:
{question}

Respuesta:
""".strip()

    def _sources_from_chunks(self, chunks: list[dict]) -> list[dict]:
        seen = set()
        sources = []
        for chunk in chunks:
            metadata = chunk["metadata"]
            key = (
                metadata.get("filename"),
                metadata.get("page"),
                metadata.get("chunk_number"),
            )
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "filename": metadata.get("filename"),
                    "file_type": metadata.get("file_type"),
                    "page": metadata.get("page"),
                    "chunk_number": metadata.get("chunk_number"),
                    "upload_date": metadata.get("upload_date"),
                }
            )
        return sources
