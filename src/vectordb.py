"""ChromaDB wrapper — HttpClient (C/S) or PersistentClient (embedded)."""

from __future__ import annotations

import logging
from typing import List, Optional, Dict, Any

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages a ChromaDB collection of embedded financial chunks.

    Supports two modes:
      mode="http"  → chromadb.HttpClient (server must be running)
      mode="local" → chromadb.PersistentClient (embedded, single-process)
    """

    def __init__(
        self,
        persist_directory: str,
        collection_name: str,
        mode: str = "http",
        host: str = "localhost",
        port: int = 8000,
    ):
        if mode == "http":
            self.client = chromadb.HttpClient(host=host, port=port)
        else:
            self.client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )
        self.collection_name = collection_name

    def get_or_create(self, embedding_dim: int) -> chromadb.Collection:
        """Return existing collection or create a new one."""
        existing = [c.name for c in self.client.list_collections()]
        if self.collection_name in existing:
            col = self.client.get_collection(self.collection_name)
            logger.info("Found existing collection '%s': %d documents",
                        self.collection_name, col.count())
            return col

        logger.info("Creating new collection '%s'", self.collection_name)
        return self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        collection: chromadb.Collection,
        ids: List[str],
        documents: List[str],
        metadatas: List[dict],
        embeddings: List[List[float]],
        batch_size: int = 100,
    ) -> None:
        """Insert chunks in batches."""
        total = len(ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            collection.add(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                embeddings=embeddings[start:end],
            )
            if end % 500 == 0 or end == total:
                logger.info("  Inserted %d / %d", end, total)

    def query(
        self,
        collection: chromadb.Collection,
        query_texts: Optional[List[str]] = None,
        query_embeddings: Optional[List[List[float]]] = None,
        n_results: int = 5,
        where: Optional[dict] = None,
    ) -> dict:
        """Query the collection."""
        kwargs: Dict[str, Any] = {"n_results": n_results}
        if where:
            kwargs["where"] = where
        if query_embeddings:
            return collection.query(query_embeddings=query_embeddings, **kwargs)
        elif query_texts:
            return collection.query(query_texts=query_texts, **kwargs)
        else:
            raise ValueError("Either query_texts or query_embeddings required")

    def get_all(self, collection: chromadb.Collection) -> dict:
        """Return all documents with their metadata and IDs."""
        return collection.get()
