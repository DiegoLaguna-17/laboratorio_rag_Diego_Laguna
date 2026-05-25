import pytest
from app.chunking import TextChunker, TextChunk

def test_text_chunker_initialization():
    chunker = TextChunker(chunk_size=100, overlap=20)
    assert chunker.chunk_size == 100
    assert chunker.overlap == 20

def test_text_chunker_invalid_params():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, overlap=-1)

def test_text_chunker_split():
    chunker = TextChunker(chunk_size=10, overlap=2)
    parts = [{"text": "Hello world this is a test", "page": 1}]
    chunks = chunker.split(parts)
    
    assert len(chunks) == 3
    assert chunks[0].text == "Hello worl"
    assert chunks[0].page == 1
    assert chunks[0].chunk_number == 1
    
    assert chunks[1].text == "rld this i"
    assert chunks[1].page == 1
    assert chunks[1].chunk_number == 2
    
    assert chunks[2].text == "s is a tes"
    assert chunks[2].page == 1
    assert chunks[2].chunk_number == 3
