from abc import ABC, abstractmethod
import logging

from google import genai
from google.genai.errors import APIError
from openai import AzureOpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)


class AIProvider(ABC):
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def generate_answer(self, prompt: str) -> str:
        raise NotImplementedError


class GeminiProvider(AIProvider):
    def __init__(self):
        self.settings = get_settings()
        if not self.settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is required for Gemini.")
        self.client = genai.Client(api_key=self.settings.google_api_key)
        self.chat_model = self.settings.gemini_chat_model or "gemini-2.0-flash"
        logger.info("gemini_provider_initialized chat_model=%s", self.chat_model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text, task_type="retrieval_document") for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text, task_type="retrieval_query")

    def generate_answer(self, prompt: str) -> str:
        logger.info(
            "gemini_chat_request model=%s prompt_size=%s",
            self.chat_model,
            len(prompt),
        )
        response = self.client.models.generate_content(
            model=self.chat_model,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if text is None:
            text = str(response)
        answer = str(text).strip()
        logger.info("gemini_chat_response model=%s answer_size=%s", self.chat_model, len(answer))
        return answer

    def _embed(self, text: str, task_type: str) -> list[float]:
        logger.info(
            "gemini_embedding_request model=%s task_type=%s text_size=%s",
            self.settings.gemini_embedding_model,
            task_type,
            len(text),
        )
        response = self.client.models.embed_content(
            model=self.settings.gemini_embedding_model,
            contents=text,
        )
        embedding_obj = response.embeddings[0]
        values = getattr(embedding_obj, "values", embedding_obj)
        embedding = list(values)
        logger.info(
            "gemini_embedding_response model=%s dimensions=%s",
            self.settings.gemini_embedding_model,
            len(embedding),
        )
        return embedding


class AzureOpenAIProvider(AIProvider):
    def __init__(self):
        self.settings = get_settings()
        if not self.settings.azure_openai_api_key or not self.settings.azure_openai_endpoint:
            raise RuntimeError("Azure OpenAI credentials are required for fallback.")
        self.client = AzureOpenAI(
            api_key=self.settings.azure_openai_api_key,
            api_version="2024-02-01",
            azure_endpoint=self.settings.azure_openai_endpoint,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            input=texts,
            model=self.settings.azure_openai_embedding_deployment,
        )
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            input=[text],
            model=self.settings.azure_openai_embedding_deployment,
        )
        return response.data[0].embedding

    def generate_answer(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.azure_openai_chat_deployment,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""


class FallbackAIProvider(AIProvider):
    def __init__(self):
        self.primary = GeminiProvider()
        self.fallback = None

    def _get_fallback(self) -> AIProvider:
        if self.fallback is None:
            logger.info("Initializing AzureOpenAIProvider as fallback.")
            self.fallback = AzureOpenAIProvider()
        return self.fallback

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.primary.embed_documents(texts)
        except APIError as exc:
            if getattr(exc, "code", None) == 429 or "429" in str(exc):
                logger.warning("Gemini API quota exhausted (429). Falling back to Azure OpenAI.")
                return self._get_fallback().embed_documents(texts)
            raise

    def embed_query(self, text: str) -> list[float]:
        try:
            return self.primary.embed_query(text)
        except APIError as exc:
            if getattr(exc, "code", None) == 429 or "429" in str(exc):
                logger.warning("Gemini API quota exhausted (429). Falling back to Azure OpenAI.")
                return self._get_fallback().embed_query(text)
            raise

    def generate_answer(self, prompt: str) -> str:
        try:
            return self.primary.generate_answer(prompt)
        except APIError as exc:
            if getattr(exc, "code", None) == 429 or "429" in str(exc):
                logger.warning("Gemini API quota exhausted (429). Falling back to Azure OpenAI.")
                return self._get_fallback().generate_answer(prompt)
            raise


def get_ai_provider() -> AIProvider:
    return FallbackAIProvider()
