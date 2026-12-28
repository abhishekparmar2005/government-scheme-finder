"""Thin wrapper around a persistent ChromaDB collection (cosine similarity)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings


class VectorStore:
    def __init__(self, persist_dir: Path | str, collection_name: str):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self._open()

    def _open(self):
        return self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:  # collection did not exist yet
            pass
        self.collection = self._open()

    def add(self, ids: list[str], texts: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None:
        self.collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def count(self) -> int:
        return self.collection.count()

    def query(self, embedding: list[float], k: int, sources: list[str] | None = None) -> list[dict[str, Any]]:
        total = self.count()
        if total == 0:
            return []
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(k, total),
            where={"source": {"$in": sources}} if sources else None,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"text": doc, "metadata": meta, "score": 1.0 - float(dist)})  # cosine similarity
        return hits

    def sources(self) -> list[dict[str, Any]]:
        """One row per indexed document: scheme name, file, number of chunks."""
        if self.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        agg: dict[str, dict[str, Any]] = {}
        for meta in data["metadatas"]:
            row = agg.setdefault(meta["source"], {"source": meta["source"], "scheme": meta["scheme"], "chunks": 0})
            row["chunks"] += 1
        return sorted(agg.values(), key=lambda r: r["source"])
