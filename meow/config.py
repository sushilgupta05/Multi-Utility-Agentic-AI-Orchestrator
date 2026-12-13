"""Read local configuration without opening external connections."""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigurationError(ValueError):
    """A required application setting is missing."""


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(repr=False)
    postgres_uri: str = field(repr=False)
    gemini_api_key: str = field(default="", repr=False)
    pinecone_api_key: str = field(default="", repr=False)
    alpha_vantage_api_key: str = field(default="", repr=False)
    pinecone_index_name: str = "multi-agent"
    chat_model: str = "openai/gpt-oss-120b"
    gemini_embedding_model: str = "gemini-embedding-2"
    request_timeout: float = 30


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    required = ("GROQ_API_KEY", "POSTGRES_URI")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        raise ConfigurationError(
            "Add these settings to .env or the environment: " + ", ".join(missing)
        )
    return Settings(
        groq_api_key=os.environ["GROQ_API_KEY"],
        postgres_uri=os.environ["POSTGRES_URI"],
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        pinecone_api_key=os.getenv("PINECONE_API_KEY", ""),
        alpha_vantage_api_key=os.getenv("ALPHA_VANTAGE_API_KEY", ""),
        pinecone_index_name=os.getenv("PINECONE_INDEX_NAME") or "multi-agent",
    )
