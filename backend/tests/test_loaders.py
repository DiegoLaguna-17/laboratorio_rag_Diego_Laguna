import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path
from PIL import Image
from app.loaders import DocumentLoader, TesseractOCRProvider

def test_tesseract_ocr_provider():
    provider = TesseractOCRProvider()
    with patch("app.loaders.pytesseract.image_to_string", return_value="mocked text") as mock_tesseract:
        image = MagicMock(spec=Image.Image)
        result = provider.extract_text_from_image(image)
        assert result == "mocked text"
        mock_tesseract.assert_called_once_with(image)

def test_document_loader_unsupported():
    loader = DocumentLoader()
    with pytest.raises(ValueError, match="Unsupported file type"):
        loader.load(Path("test.xyz"))

def test_document_loader_txt(tmp_path):
    loader = DocumentLoader()
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("Hello text")
    parts = loader.load(txt_file)
    assert len(parts) == 1
    assert parts[0]["text"] == "Hello text"
    assert parts[0]["page"] is None

def test_document_loader_image():
    loader = DocumentLoader()
    loader.ocr_provider.extract_text_from_image = MagicMock(return_value="image text")
    with patch("app.loaders.Image.open") as mock_open:
        mock_open.return_value.__enter__.return_value = MagicMock()
        parts = loader._load_image(Path("test.png"))
        assert len(parts) == 1
        assert parts[0]["text"] == "image text"
