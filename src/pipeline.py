"""End-to-end pipeline: HTML → structured pages → sections → semantic chunks.

Usage:
    python src/pipeline.py                        # process all filings
    python src/pipeline.py --file data/tsla-2023-10K.html  # single file
    python src/pipeline.py --output chunks.jsonl
"""

from __future__ import annotations

import os
import json
import glob
import argparse

from parser import EnhancedHTMLParser
from section_detector import detect_sections, collect_tables_for_subsection
from semantic_chunker import chunk_sections


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(DATA_DIR, "chunks")


def process_filing(filepath: str) -> list[dict]:
    """Run the full pipeline on a single filing.

    Phase 1: EnhancedHTMLParser  → List[StructuredPage]
    Phase 2: SectionDetector     → SectionNode tree
    Phase 3: SemanticChunker     → List[SemanticChunk]
    """
    parser = EnhancedHTMLParser(filepath)
    pages = parser.parse()

    if not pages:
        print(f"  WARNING: No pages extracted from {os.path.basename(filepath)}")
        return []

    sections = detect_sections(pages, parser.metadata["doc_type"])
    chunks = chunk_sections(pages, sections, parser.metadata)

    return [c.to_dict() for c in chunks]


def run_all(output_path: str | None = None) -> None:
    """Process all HTML filings and write chunks to JSONL."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    html_files = sorted(glob.glob(os.path.join(DATA_DIR, "tsla-*.html")))
    if not html_files:
        print("No tsla-*.html files found in data/")
        return

    print(f"Processing {len(html_files)} filing(s)...\n")

    all_chunks: list[dict] = []

    for filepath in html_files:
        fname = os.path.basename(filepath)
        print(f"  {fname} ... ", end="", flush=True)

        try:
            chunk_dicts = process_filing(filepath)
            all_chunks.extend(chunk_dicts)
            print(f"{len(chunk_dicts)} chunks")
        except Exception as exc:
            print(f"ERROR: {exc}")
            import traceback
            traceback.print_exc()

    # Write output
    out = output_path or os.path.join(OUTPUT_DIR, "chunks.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    print(f"\nDone. {len(all_chunks)} total chunks written to {out}")

    # Quick stats
    if all_chunks:
        tokens = [c["tokens"] for c in all_chunks]
        tables = sum(1 for c in all_chunks if c["has_table"])
        with_section = sum(1 for c in all_chunks if c["section_title"])
        print(f"  Avg tokens/chunk: {sum(tokens)/len(tokens):.0f}")
        print(f"  Min tokens: {min(tokens)}, Max tokens: {max(tokens)}")
        print(f"  Chunks with tables: {tables}/{len(all_chunks)}")
        print(f"  Chunks with section_title: {with_section}/{len(all_chunks)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SEC Filing → Semantic Chunks")
    ap.add_argument("--file", help="Process a single file instead of all")
    ap.add_argument("--output", help="Output file path (default: data/chunks/chunks.jsonl)")
    args = ap.parse_args()

    if args.file:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        chunk_dicts = process_filing(args.file)
        out = args.output or os.path.join(OUTPUT_DIR, "chunks.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for ch in chunk_dicts:
                f.write(json.dumps(ch, ensure_ascii=False) + "\n")
        print(f"Wrote {len(chunk_dicts)} chunks to {out}")

        if chunk_dicts:
            tokens = [c["tokens"] for c in chunk_dicts]
            tables = sum(1 for c in chunk_dicts if c["has_table"])
            with_section = sum(1 for c in chunk_dicts if c["section_title"])
            print(f"  Avg tokens: {sum(tokens)/len(tokens):.0f}")
            print(f"  Range: {min(tokens)}-{max(tokens)}")
            print(f"  With tables: {tables}/{len(chunk_dicts)}")
            print(f"  With section_title: {with_section}/{len(chunk_dicts)}")
    else:
        run_all(args.output)


if __name__ == "__main__":
    main()
