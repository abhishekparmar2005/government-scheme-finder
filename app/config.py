"""Central configuration. Everything can be overridden with environment variables or a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    chroma_dir: Path
    collection: str
    embedding_backend: str  # "sentence-transformers" (default) or "hashing" (offline dev/tests only)
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_score: float  # minimum cosine similarity for a passage to be used as evidence
    llm_provider: str  # "anthropic", "openai" (any OpenAI-compatible API, incl. free tiers) or "none"
    llm_model: str
    llm_max_tokens: int
    llm_base_url: str  # only for provider=openai (Gemini, Groq, OpenRouter, Ollama ...)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(os.getenv("DATA_DIR", BASE_DIR / "data" / "pdfs")),
            chroma_dir=Path(os.getenv("CHROMA_DIR", BASE_DIR / "data" / "chroma")),
            collection=os.getenv("COLLECTION_NAME", "schemes"),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformers"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
            top_k=int(os.getenv("TOP_K", "4")),
            min_score=float(os.getenv("MIN_SCORE", "0.25")),
            llm_provider=os.getenv("LLM_PROVIDER", "anthropic"),
            llm_model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "700")),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
