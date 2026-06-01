"""Hybrid search: BM25 (keyword) + vector (semantic) with RRF fusion.

Vector search goes through ChromaDB HttpClient (C/S mode).
BM25 is built in-memory from chunks.jsonl.
RRF fusion combines both result lists.

Usage:
    python src/hybrid_search.py -q "free cash flow 2022" -k 5 --compare
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import logging
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

sys.path.insert(0, os.path.dirname(__file__))
from embedder import build_embedder, Embedder
from vectordb import VectorStore

logger = logging.getLogger(__name__)


def _normalize_where(where: Optional[dict]) -> Optional[dict]:
    """Convert multi-key where to ChromaDB-compatible $and format."""
    if not where or len(where) <= 1:
        return where
    return {"$and": [{k: v} for k, v in where.items()]}


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r'([$%])', r' \1 ', text)
    return re.findall(r'[a-z0-9_]+|\$|%', text)


class HybridSearcher:
    """BM25 + ChromaDB-vector hybrid retriever with RRF fusion."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        embeddings: np.ndarray,
        metadatas: List[dict],
        kw_weight: float = 0.3,
        vec_weight: float = 0.7,
        rrf_k: int = 60,
        oversampling: int = 20,
    ):
        self.store = store
        self.embedder = embedder
        self.embeddings = embeddings      # (N, D) float32, L2-normalised
        self.metadatas = metadatas
        self.kw_weight = kw_weight
        self.vec_weight = vec_weight
        self.rrf_k = rrf_k
        self.oversampling = oversampling

        # Build BM25 from metadatas (embedding_text)
        self._bm25_docs = [m.get("embedding_text", m.get("content", "")) for m in metadatas]
        self._bm25_ids = [m["chunk_id"] for m in metadatas]
        tokenized = [_tokenize(d) for d in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index: %d docs", len(metadatas))

    # ------------------------------------------------------------------
    # BM25
    # ------------------------------------------------------------------

    def _filter_by_where(self, indices: List[int], where: Optional[dict]) -> List[int]:
        if not where:
            return indices
        out: List[int] = []
        for idx in indices:
            meta = self.metadatas[idx]
            ok = True
            for key, value in where.items():
                mv = meta.get(key)
                if isinstance(value, dict):
                    op, operand = next(iter(value.items()))
                    if op == "$gte" and not (isinstance(mv, (int, float)) and mv >= operand):
                        ok = False
                    elif op == "$lte" and not (isinstance(mv, (int, float)) and mv <= operand):
                        ok = False
                    elif op == "$eq" and mv != operand:
                        ok = False
                elif mv != value:
                    ok = False
            if ok:
                out.append(idx)
        return out

    def _bm25_search(self, query: str, top_n: int = 20,
                     where: Optional[dict] = None) -> List[Tuple[int, float]]:
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        if where:
            candidates = [idx for idx, _ in ranked[:100]]
            filtered = set(self._filter_by_where(candidates, where))
            ranked = [(idx, sc) for idx, sc in ranked if idx in filtered]
        return ranked[:top_n]

    # ------------------------------------------------------------------
    # Vector (ChromaDB HttpClient)
    # ------------------------------------------------------------------

    def _vector_search(self, collection, query: str, top_n: int = 20,
                       where: Optional[dict] = None) -> List[Tuple[str, float]]:
        query_vec = self.embedder.embed([query])[0]
        results = self.store.query(
            collection,
            query_embeddings=[query_vec],
            n_results=top_n,
            where=where,
        )
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        return list(zip(ids, distances))

    # ------------------------------------------------------------------
    # RRF fusion
    # ------------------------------------------------------------------

    def _rrf_fusion(
        self,
        bm25_ranked: List[Tuple[int, float]],
        vec_ranked: List[Tuple[str, float]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        rrf: Dict[str, float] = {}
        id_to_meta: Dict[str, dict] = {}

        # Build id→meta from metadatas
        for m in self.metadatas:
            id_to_meta[m["chunk_id"]] = m

        for rank, (idx, _) in enumerate(bm25_ranked):
            cid = self._bm25_ids[idx] if idx < len(self._bm25_ids) else ""
            if cid:
                rrf[cid] = rrf.get(cid, 0.0) + self.kw_weight / (self.rrf_k + rank + 1)

        for rank, (cid, _) in enumerate(vec_ranked):
            rrf[cid] = rrf.get(cid, 0.0) + self.vec_weight / (self.rrf_k + rank + 1)

        sorted_ids = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for cid, score in sorted_ids:
            m = id_to_meta.get(cid, {})
            results.append({
                "chunk_id": cid,
                "score": round(score, 6),
                "content": m.get("content", ""),
                "embedding_text": m.get("embedding_text", ""),
                "source_file": m.get("source_file", ""),
                "doc_type": m.get("doc_type", ""),
                "year": m.get("year", 0),
                "quarter": m.get("quarter", ""),
                "part": m.get("part", ""),
                "item": m.get("item", ""),
                "section_title": m.get("section_title", ""),
                "section_path": m.get("section_path", ""),
                "has_table": m.get("has_table", False),
                "page_range": m.get("page_range", ""),
            })
        return results

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def search(self, collection, query: str, top_k: int = 5,
               where: Optional[dict] = None) -> List[Dict[str, Any]]:
        n = max(top_k, self.oversampling)
        chroma_where = _normalize_where(where)
        bm25 = self._bm25_search(query, top_n=n, where=where)
        vec = self._vector_search(collection, query, top_n=n, where=chroma_where)
        return self._rrf_fusion(bm25, vec, top_k=top_k)

    def search_pure_vector(self, collection, query: str, top_k: int = 5,
                           where: Optional[dict] = None) -> List[Dict[str, Any]]:
        vec = self._vector_search(collection, query, top_n=top_k,
                                  where=_normalize_where(where))
        id_to_meta = {m["chunk_id"]: m for m in self.metadatas}
        results = []
        for cid, dist in vec:
            m = id_to_meta.get(cid, {})
            results.append({
                "chunk_id": cid,
                "score": round(1.0 - dist, 4),
                "content": m.get("content", ""),
                "section_title": m.get("section_title", ""),
                "section_path": m.get("section_path", ""),
                "year": m.get("year", 0),
                "quarter": m.get("quarter", ""),
            })
        return results


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main() -> None:
    import argparse
    sys.stdout.reconfigure(encoding='utf-8')
    logging.basicConfig(level=logging.WARNING)

    PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    with open(os.path.join(PROJECT, "config.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    hy_cfg = config.get("hybrid_search", {})
    db_cfg = config.get("chromadb", {})
    data_dir = os.path.join(PROJECT, "data", "vectordb")

    ap = argparse.ArgumentParser(description="Hybrid search (ChromaDB + BM25)")
    ap.add_argument("--query", "-q", default="free cash flow 2022")
    ap.add_argument("--top-k", "-k", type=int, default=5)
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--doc-type", default=None, dest="doc_type")
    ap.add_argument("--item", default=None)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    # Load embeddings + metadatas (for BM25 side)
    embeddings = np.load(os.path.join(data_dir, "embeddings.npy"))
    with open(os.path.join(data_dir, "metadatas.json"), "r", encoding="utf-8") as f:
        metadatas = json.load(f)

    embedder = build_embedder(config)

    # Connect to ChromaDB server
    mode = db_cfg.get("mode", "http")
    host = db_cfg.get("host", "localhost")
    port = db_cfg.get("port", 8000)
    collection_name = db_cfg.get("collection_name", "tesla_financial")

    store = VectorStore("", collection_name, mode=mode, host=host, port=port)
    col = store.client.get_collection(collection_name)
    logger.info("Connected to ChromaDB: %d docs in '%s'", col.count(), collection_name)

    searcher = HybridSearcher(
        store=store,
        embedder=embedder,
        embeddings=embeddings,
        metadatas=metadatas,
        kw_weight=hy_cfg.get("kw_weight", 0.3),
        vec_weight=hy_cfg.get("vec_weight", 0.7),
        rrf_k=hy_cfg.get("rrf_k", 60),
        oversampling=hy_cfg.get("oversampling", 20),
    )

    where = {}
    if args.year:
        where["year"] = args.year
    if args.doc_type:
        where["doc_type"] = args.doc_type
    if args.item:
        where["item"] = args.item

    print(f"\n{'='*70}")
    print(f"Query: {args.query}")
    if where:
        print(f"Filters: {where}")
    print(f"{'='*70}\n")

    if args.compare:
        print("--- Pure Vector ---")
        t0 = time.time()
        for i, r in enumerate(searcher.search_pure_vector(col, args.query, top_k=args.top_k, where=where)):
            print(f"  #{i+1} [{r['chunk_id'][:35]}] score={r['score']:.4f}")
            print(f"      {r['section_path'][:90]}")
            print(f"      {r['content'][:150].replace(chr(10), ' ')}...")
            print()
        print(f"  ({time.time()-t0:.3f}s)")

    print("--- Hybrid (BM25 + Vector RRF) ---")
    t0 = time.time()
    for i, r in enumerate(searcher.search(col, args.query, top_k=args.top_k, where=where)):
        print(f"  #{i+1} [{r['chunk_id'][:35]}] score={r['score']:.4f}")
        print(f"      {r['section_path'][:90]}")
        print(f"      {r['content'][:150].replace(chr(10), ' ')}...")
        print()
    print(f"  ({time.time()-t0:.3f}s)")


if __name__ == "__main__":
    main()
