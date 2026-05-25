from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path

import fitz
import pytesseract
from docx import Document
from PIL import Image


class ExtractedPart(dict):
    text: str
    page: int | None


class OCRProvider(ABC):
    @abstractmethod
    def extract_text_from_image(self, image: Image.Image) -> str:
        raise NotImplementedError


class TesseractOCRProvider(OCRProvider):
    def extract_text_from_image(self, image: Image.Image) -> str:
        return pytesseract.image_to_string(image)


class DocumentLoader:
    def __init__(self, ocr_provider: OCRProvider | None = None):
        self.ocr_provider = ocr_provider or TesseractOCRProvider()

    def load(self, file_path: Path) -> list[dict]:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self._load_pdf(file_path)
        if suffix in {".png", ".jpg", ".jpeg"}:
            return self._load_image(file_path)
        if suffix == ".txt":
            return self._load_txt(file_path)
        if suffix == ".docx":
            return self._load_docx(file_path)
        raise ValueError(f"Unsupported file type: {suffix}")

    def _load_pdf(self, file_path: Path) -> list[dict]:
        parts: list[dict] = []
        with fitz.open(file_path) as pdf:
            for page_index, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if not text:
                    pix = page.get_pixmap(dpi=200)
                    image = Image.open(BytesIO(pix.tobytes("png")))
                    text = self.ocr_provider.extract_text_from_image(image).strip()
                if text:
                    parts.append({"text": text, "page": page_index})
        return parts

    def _load_image(self, file_path: Path) -> list[dict]:
        with Image.open(file_path) as image:
            text = self.ocr_provider.extract_text_from_image(image).strip()
        return [{"text": text, "page": None}] if text else []

    def _load_txt(self, file_path: Path) -> list[dict]:
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        return [{"text": text, "page": None}] if text else []

    def _load_docx(self, file_path: Path) -> list[dict]:
        document = Document(file_path)
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        text = "\n".join(paragraphs)
        return [{"text": text, "page": None}] if text else []


class AzureDocumentIntelligenceOCRProvider(OCRProvider):
    def extract_text_from_image(self, image: Image.Image) -> str:
        raise NotImplementedError(
            "Implement Azure Document Intelligence here and inject this provider in DocumentLoader."
        )
