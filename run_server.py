"""Start ChromaDB server for tesla-financial-rag.

Usage:
    python run_server.py              # default: port 8000, data/vectordb
    python run_server.py --port 9000
    python run_server.py --reset      # wipe existing data and start fresh

Keep this running in a dedicated terminal while using
index_pipeline.py or hybrid_search.py.
"""

from __future__ import annotations

import os
import sys
import argparse

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser(description="ChromaDB server launcher")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--reset", action="store_true",
                    help="Delete existing data before starting")
    args = ap.parse_args()

    persist_dir = os.path.join(PROJECT_ROOT, "data", "vectordb")
    # ⚠️ ChromaDB's HNSW C++ code cannot handle paths with non-ASCII characters.
    # If your project path contains non-ASCII characters (e.g. Chinese),
    # set the CHROMA_PERSIST_DIR environment variable to a pure-ASCII path,
    # or override persist_dir here.
    persist_dir = os.environ.get("CHROMA_PERSIST_DIR", persist_dir)

    if args.reset and os.path.exists(persist_dir):
        import shutil
        shutil.rmtree(persist_dir)
        print(f"Deleted {persist_dir}")

    os.makedirs(persist_dir, exist_ok=True)

    # ChromaDB 1.5.9 reads these env vars automatically via pydantic-settings
    os.environ["IS_PERSISTENT"] = "True"
    os.environ["PERSIST_DIRECTORY"] = persist_dir
    os.environ["CHROMA_SERVER_HOST"] = args.host
    os.environ["CHROMA_SERVER_HTTP_PORT"] = str(args.port)
    os.environ["ANONYMIZED_TELEMETRY"] = "False"

    import uvicorn
    print(f"ChromaDB server: http://{args.host}:{args.port}")
    print(f"Data directory:   {persist_dir}")
    print("Keep this terminal open. Press Ctrl+C to stop.\n")

    uvicorn.run(
        "chromadb.app:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
