import dataclasses
import shutil
from pathlib import Path

import pytest

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.ingest import ingest
from app.rag import RAGPipeline
from app.vectorstore import VectorStore

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


@pytest.fixture()
def settings(tmp_path):
    return dataclasses.replace(
        Settings.from_env(),
        chroma_dir=tmp_path / "chroma",
        collection="test",
        embedding_backend="hashing",
        llm_provider="none",
        min_score=0.2,
        chunk_size=400,
        chunk_overlap=60,
    )


@pytest.fixture()
def indexed(settings, tmp_path):
    """A pipeline over the sample documents (no LLM, offline hashing embedder)."""
    data = tmp_path / "docs"
    shutil.copytree(SAMPLE_DIR, data)
    embedder = HashingEmbedder()
    store = VectorStore(settings.chroma_dir, settings.collection)
    ingest(settings=settings, embedder=embedder, store=store, data_dir=data)
    return RAGPipeline(settings=settings, embedder=embedder, store=store, llm=None)
