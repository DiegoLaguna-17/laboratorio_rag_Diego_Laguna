from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int | None
    chunk_number: int


class TextChunker:
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, parts: list[dict]) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        chunk_number = 1
        for part in parts:
            text = " ".join(part["text"].split())
            start = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append(
                        TextChunk(
                            text=chunk_text,
                            page=part.get("page"),
                            chunk_number=chunk_number,
                        )
                    )
                    chunk_number += 1
                if end == len(text):
                    break
                start = end - self.overlap
        return chunks
