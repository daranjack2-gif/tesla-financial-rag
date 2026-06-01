"""Vector indexing pipeline.

Reads chunks.jsonl, embeds every chunk, stores in ChromaDB (C/S mode),
and also saves embeddings.npy + metadatas.json for hybrid_search.py.

Usage:
    # Terminal 1: python run_server.py
    # Terminal 2: python src/index_pipeline.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import logging
import argparse

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(__file__))

from embedder import build_embedder, Embedder
from vectordb import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_chunks(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Embed chunks and index into ChromaDB")
    ap.add_argument("--config", default=os.path.join(PROJECT_ROOT, "config.yaml"))
    ap.add_argument("--provider", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--input", default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.provider:
        config.setdefault("embedding", {})["provider"] = args.provider
    if args.batch_size:
        config.setdefault("embedding", {})["batch_size"] = args.batch_size

    chunks_path = args.input or os.path.join(
        PROJECT_ROOT, config.get("input", {}).get("chunks_file", "data/chunks/chunks.jsonl")
    )

    # 1. Load chunks
    logger.info("Loading chunks from %s ...", chunks_path)
    chunks = load_chunks(chunks_path)
    logger.info("Loaded %d chunks", len(chunks))
    if not chunks:
        return

    # 2. Build embedder
    embedder: Embedder = build_embedder(config)
    logger.info("Provider: %s, dim: %d", config["embedding"]["provider"], embedder.dim())

    # 3. Embed all texts
    batch_size = config["embedding"].get("batch_size", 32)
    texts = [c["embedding_text"] for c in chunks]

    logger.info("Embedding %d texts (batch_size=%d) ...", len(texts), batch_size)
    t0 = time.time()

    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        all_vectors.extend(embedder.embed(texts[start:end]))
        if end % 500 == 0 or end == len(texts):
            elapsed = time.time() - t0
            logger.info("  Embedded %d / %d  (%.1f texts/s)", end, len(texts),
                        end / elapsed if elapsed > 0 else 0)

    elapsed = time.time() - t0
    logger.info("Embedding done in %.1f s (%.1f texts/s)", elapsed, len(texts) / elapsed)

    # 4. Save embeddings.npy for hybrid search (BM25 loads from chunks.jsonl)
    emb_matrix = np.array(all_vectors, dtype=np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_matrix = emb_matrix / norms

    output_dir = os.path.join(PROJECT_ROOT, "data", "vectordb")
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "embeddings.npy"), emb_matrix)
    logger.info("Saved embeddings.npy  shape=%s  size=%.1f MB",
                emb_matrix.shape, emb_matrix.nbytes / (1024 * 1024))

    # 5. Build metadatas
    metadatas = []
    for c in chunks:
        metadatas.append({
            "source_file": str(c.get("source_file", "")),
            "doc_type": str(c.get("doc_type", "")),
            "year": int(c.get("year", 0)),
            "quarter": str(c.get("quarter", "")),
            "part": str(c.get("part") or ""),
            "item": str(c.get("item") or ""),
            "section_title": str(c.get("section_title") or ""),
            "section_path": str(c.get("section_path", "")),
            "has_table": bool(c.get("has_table", False)),
            "table_count": int(c.get("table_count", 0)),
            "tokens": int(c.get("tokens", 0)),
            "page_range": str(c.get("page_range", [])),
        })
    # Also save for hybrid_search.py
    full_metas = []
    for c in chunks:
        full_metas.append({
            "chunk_id": c["chunk_id"],
            "embedding_text": c["embedding_text"],
            "content": c["content"],
            "source_file": c.get("source_file", ""),
            "doc_type": c.get("doc_type", ""),
            "year": c.get("year", 0),
            "quarter": c.get("quarter", ""),
            "part": c.get("part") or "",
            "item": c.get("item") or "",
            "section_title": c.get("section_title") or "",
            "section_path": c.get("section_path", ""),
            "has_table": c.get("has_table", False),
            "page_range": str(c.get("page_range", [])),
        })
    with open(os.path.join(output_dir, "metadatas.json"), "w", encoding="utf-8") as f:
        json.dump(full_metas, f, ensure_ascii=False)
    logger.info("Saved metadatas.json  (%d entries)", len(full_metas))

    # 6. Store in ChromaDB via PersistentClient (embedded mode).
    #    Uses PersistentClient to ensure HNSW binary files are properly
    #    created. The path MUST be pure ASCII — chroma-hnswlib's C++ code
    #    silently fails on paths with non-ASCII characters (e.g., Chinese).
    db_cfg = config.get("chromadb", {})
    collection_name = db_cfg.get("collection_name", "tesla_financial")
    persist_dir = db_cfg.get("persist_directory", "data/vectordb")

    logger.info("Storing in ChromaDB [local]: %s  collection: %s",
                persist_dir, collection_name)
    store = VectorStore(persist_dir, collection_name, mode="local")

    ids_list = [c["chunk_id"] for c in chunks]
    try:
        store.client.delete_collection(collection_name)
        logger.info("  Deleted existing collection to re-index")
    except Exception:
        pass

    col = store.get_or_create(embedder.dim())
    store.add_chunks(col, ids_list, texts, metadatas, all_vectors, batch_size=100)

    logger.info("Done. Collection '%s' now has %d documents.", collection_name, col.count())

    # 7. Sanity check
    logger.info("Running sanity query ...")
    results = store.query(
        col,
        query_texts=["revenue from automotive sales"],
        n_results=3,
    )
    for i, (doc_id, dist) in enumerate(zip(
        results["ids"][0], results["distances"][0]
    )):
        logger.info("  #%d  %s  (distance=%.4f)", i + 1, doc_id, dist)

    logger.info("Indexing complete. You can now start the server and run QA queries.")


if __name__ == "__main__":
    main()
