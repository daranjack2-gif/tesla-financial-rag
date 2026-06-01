"""LlamaIndex full-stack RAG: SubQuestionQueryEngine + dynamic local BM25 + ChromaDB.

Cross-lingual decomposition (Chinese → English), multi-hop orchestration,
and hybrid retrieval (vector + BM25, RRF fusion) per sub-question.

Usage:
    set DEEPSEEK_API_KEY=sk-...
    python src/qa_pipeline_v2.py -q "对比2020年至2023年的10-K文件..."
"""

from __future__ import annotations

import os
import sys
import logging

sys.path.insert(0, os.path.dirname(__file__))
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from qa_engine import QASystem, PROJECT_ROOT

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


def main() -> None:
    import argparse

    sys.stdout.reconfigure(encoding='utf-8')

    ap = argparse.ArgumentParser(description="LlamaIndex Multi-hop QA")
    ap.add_argument("--query", "-q", required=True)
    ap.add_argument("--doc-types", nargs="*", default=None,
                    help="Filter by doc types, e.g. --doc-types 10-K 10-Q")
    ap.add_argument("--years", nargs="*", type=int, default=None,
                    help="Filter by years, e.g. --years 2021 2023")
    args = ap.parse_args()

    # Build system
    print("Initializing QASystem ...")
    qa = QASystem(os.path.join(PROJECT_ROOT, "config.yaml"))
    print(f"  {len(qa.all_tools)} tools loaded")
    print(f"  Years: {qa.available_years}")
    print(f"  Doc types: {qa.available_doc_types}")

    # Pre-flight check
    print("Pre-flight: testing connectivity ...")
    status = qa.check_connectivity()
    if not status["healthy"]:
        print(f"\n[FATAL] Connectivity check FAILED:")
        for err in status["errors"]:
            print(f"  - {err}")
        sys.exit(1)
    print(f"  ChromaDB OK ({status.get('chroma_docs', '?')} docs)")
    print(f"  LLM OK: {status.get('llm_test', '?')}")

    # Run
    print(f"\n{'='*60}")
    print(f"QUESTION: {args.query}")
    if args.doc_types:
        print(f"  DOC TYPES: {args.doc_types}")
    if args.years:
        print(f"  YEARS: {args.years}")
    print(f"{'='*60}\n")

    try:
        result = qa.query(args.query, doc_types=args.doc_types, years=args.years)
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Print sub-questions
    if result.sub_questions:
        print("SUB-QUESTIONS:")
        for i, sq in enumerate(result.sub_questions, 1):
            print(f"  {i}. [{sq.tool_name}] {sq.sub_question}")
        print()

    print(f"{'='*60}")
    print("ANSWER")
    print(f"{'='*60}\n")
    print(result.answer)
    print(f"\n(elapsed: {result.elapsed_seconds:.1f}s)")


if __name__ == "__main__":
    main()
