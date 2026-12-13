"""Model clients shared by chat and document services."""

from functools import lru_cache

from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings
from langchain_groq import ChatGroq

from meow.config import get_settings


@lru_cache(maxsize=1)
def get_chat_model():
    settings = get_settings()
    return ChatGroq(
        model=settings.chat_model,
        api_key=settings.groq_api_key,
        temperature=0,
        timeout=settings.request_timeout,
        max_retries=2,
    )


class GeminiEmbeddings(Embeddings):
    """Use Gemini Embedding 2 for document and question vectors."""

    def __init__(self, api_key: str, model_name: str):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(f"title: none | text: {text}") for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(f"task: question answering | query: {text}")

    def _embed(self, text: str) -> list[float]:
        result = self.client.models.embed_content(
            model=self.model_name,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=384),
        )
        return result.embeddings[0].values


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    settings = get_settings()
    return GeminiEmbeddings(settings.gemini_api_key, settings.gemini_embedding_model)
