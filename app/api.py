"""FastAPI service.  Run:  uvicorn app.api:app --reload"""
from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .rag import RAGPipeline

app = FastAPI(
    title="Government Scheme Finder API",
    description="Multilingual (Hindi/English) RAG over government scheme documents, with citations.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    # Created on first request (loads the embedding model), then reused.
    return RAGPipeline()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["Who is eligible for this scheme?"])
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceOut(BaseModel):
    scheme: str
    source: str
    page: int
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    language: str
    grounded: bool
    sources: list[SourceOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/schemes")
def schemes(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    docs = pipeline.store.sources()
    return {"documents": docs, "total_chunks": pipeline.store.count()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    from openai import APIError, RateLimitError

    try:
        return pipeline.ask_dict(req.question, req.top_k)
    except RateLimitError:
        raise HTTPException(429, "Generation rate limit reached. Please try again later.") from None
    except APIError:
        raise HTTPException(502, "The answer service is temporarily unavailable.") from None
