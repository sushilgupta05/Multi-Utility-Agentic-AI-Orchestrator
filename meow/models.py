"""Model clients shared by chat and document services."""

from functools import lru_cache

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEndpointEmbeddings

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


@lru_cache(maxsize=1)
def get_embeddings():
    settings = get_settings()
    return HuggingFaceEndpointEmbeddings(
        model=settings.embedding_model,
        task="feature-extraction",
        huggingfacehub_api_token=settings.huggingface_api_key,
    )
