"""Unified embedding interface supporting local, OpenAI, and DashScope providers.

Usage:
    embedder = build_embedder(config)
    vectors = embedder.embed(["text 1", "text 2", ...])
"""

from __future__ import annotations

import os
import logging
from abc import ABC, abstractmethod
from typing import List, Optional

logger = logging.getLogger(__name__)


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        ...

    @abstractmethod
    def dim(self) -> int:
        ...


# ---------------------------------------------------------------------------
# Local sentence-transformers
# ---------------------------------------------------------------------------

class LocalEmbedder(Embedder):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None
        self._dim = 0

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        logger.info("Loading local model: %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)
        self._dim = self._model.get_sentence_embedding_dimension()
        logger.info("Model loaded. Dimension: %d", self._dim)

    def embed(self, texts: List[str]) -> List[List[float]]:
        self._load()
        # BGE models benefit from "passage: " prefix for retrieval
        if "bge" in self.model_name.lower():
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def dim(self) -> int:
        self._load()
        return self._dim


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

class OpenAIEmbedder(Embedder):
    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self._dim = 1536  # default for text-embedding-3-small

    def embed(self, texts: List[str]) -> List[List[float]]:
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable not set")

        client = OpenAI(api_key=api_key)
        resp = client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [d.embedding for d in resp.data]

    def dim(self) -> int:
        return self._dim


# ---------------------------------------------------------------------------
# DashScope (Alibaba Cloud)
# ---------------------------------------------------------------------------

class DashScopeEmbedder(Embedder):
    def __init__(self, model: str = "text-embedding-v2"):
        self.model = model
        self._dim = 1536

    def embed(self, texts: List[str]) -> List[List[float]]:
        import dashscope
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY environment variable not set")
        dashscope.api_key = api_key

        resp = dashscope.TextEmbedding.call(
            model=self.model,
            input=texts,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"DashScope error: {resp.code} {resp.message}")
        return [e["embedding"] for e in resp.output["embeddings"]]

    def dim(self) -> int:
        return self._dim


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_embedder(config: dict) -> Embedder:
    """Create an Embedder from a config dict.

    config["embedding"]["provider"]  → "local" | "openai" | "dashscope"
    """
    emb_cfg = config.get("embedding", {})
    provider = emb_cfg.get("provider", "local")

    if provider == "local":
        model = emb_cfg.get("local_model", "BAAI/bge-small-en-v1.5")
        return LocalEmbedder(model_name=model)

    elif provider == "openai":
        model = emb_cfg.get("openai_model", "text-embedding-3-small")
        return OpenAIEmbedder(model=model)

    elif provider == "dashscope":
        model = emb_cfg.get("dashscope_model", "text-embedding-v2")
        return DashScopeEmbedder(model=model)

    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
