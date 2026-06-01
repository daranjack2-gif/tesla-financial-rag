"""Multi-hop QA pipeline: DeepSeek decomposes (Multi-Query) → hybrid search → DeepSeek synthesizes.

Usage:
    set DEEPSEEK_API_KEY=<your-key>
    python src/qa_pipeline.py -q "2022年哪份季报提到了供应链挑战，营收环比如何？"
"""

from __future__ import annotations

import json
import os
import sys
import logging
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(__file__))

from embedder import build_embedder
from hybrid_search import HybridSearcher
from vectordb import VectorStore
from llm_client import build_llm_client, LLMClient
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DECOMPOSE_PROMPT = """You are a financial analyst assistant. Your task is to break down a user's question about Tesla's SEC filings into retrieval steps.

The available metadata filters for search are:
- year: integer (2020-2026)
- doc_type: "10-K" or "10-Q"
- quarter: "Q1", "Q2", "Q3", or "FY"
- item: e.g. "ITEM 1A", "ITEM 7"
- section_title: subsection heading text
- has_table: true/false

CRITICAL RULES FOR FILTERS (Soft Filtering):
Only apply a filter if the user's question explicitly and specifically mentions it. If you are unsure about the exact quarter, item, or section, DO NOT include that filter. Leave it blank. It is better to search broadly than to over-filter and miss critical information.

QUERY PYRAMID RULES — For each hop, generate exactly 15 queries following this 5-level structure (3 queries per level):

Level 1 (Exact): 3 queries matching the full original topic.
  Example for "China market risk": "China market risk", "Chinese market exposure", "China operations risk"

Level 2 (Drop location): 3 queries without the location constraint.
  Example: "market risk factors", "market exposure vulnerability", "emerging market risks"

Level 3 (Drop risk): 3 queries without the "risk" constraint.
  Example: "China market operations", "China business environment", "China competitive landscape"

Level 4 (Drop both — broad market): 3 broad market-related queries.
  Example: "market conditions trends", "competitive landscape automotive", "market dynamics outlook"

Level 5 (Drop both — broad risk): 3 broad risk-related queries.
  Example: "risk factors business", "operational risks challenges", "business risk uncertainties"

CRITICAL: The 15 queries MUST follow this 5-level pattern with DISTINCT scope at each level. Never just rephrase the same concept 15 times.

Output a JSON object with a "hops" array. Each hop has:
- "queries": An array of exactly 15 English keyword queries following the 5-level pyramid
- "filters": metadata filters as a dict (omit keys that are not needed)

User question: {question}

Output ONLY valid JSON, no explanation:"""


SYNTHESIZE_PROMPT = """You are a rigorous bilingual financial analyst assistant analyzing Tesla's SEC filings.
Do NOT provide brief, high-level summaries. Your task is to perform a detailed, text-based analysis of the retrieved document excerpts.

CRITICAL INSTRUCTIONS FOR OUTPUT FORMAT:
For every point, finding, or dimension you analyze, you MUST strictly follow this 3-part template:

📌 **来源 (Source):** [File Name] | [Quarter] | [Section Path]
💬 **英文原文 (Original Quote):** "..." (Extract the exact and most relevant English sentences from the context. Do not alter the original text.)
📝 **深度分析 (Detailed Analysis):** (In Chinese) Provide a thorough, in-depth analysis based strictly on the quoted text. Explain the financial, operational, or strategic implications. Compare specific data points. Do NOT just write a one-sentence summary.

Important Rules:
1. Never invent or hallucinate quotes. Only use the provided excerpts.
2. Quote specific numbers and financial metrics precisely. Double-check which figure you are referencing (e.g. total assets vs. foreign currency balance vs. total cash). Do NOT confuse different numbers from the same excerpt.
3. If the excerpts lack sufficient info to answer the user's question, state it honestly.

Retrieved excerpts:
{context}

User question: {question}

Answer:

Use the retrieved document excerpts below to answer the user's question.

CRITICAL RULES:
1. DO NOT summarize or generalize. For each finding, first quote the original English text, then provide your Chinese analysis below it.
2. Cite the source file name (e.g. "tsla-2022-10Q2"), section, and year/quarter for every quote.
3. Compare line-by-line when the question asks for comparison. Show the 2021 text vs 2023 text side by side, then analyze the differences.
4. Quote specific numbers, dates, and amounts exactly as they appear.
5. If the excerpts don't contain enough information, say so honestly rather than fabricating.
6. Structure your answer with clear headings for each dimension of comparison.
7. Answer in Chinese, but keep all direct quotes in their original English.

Retrieved excerpts:
{context}

User question: {question}

Answer:"""


def _format_context(hop_contexts: List[dict]) -> str:
    """Build a compact context string from retrieval results."""
    parts: List[str] = []
    for hc in hop_contexts:
        queries_str = " | ".join(hc.get('hop_queries', []))
        parts.append(f"\n### Hop Queries: [{queries_str}]")
        for i, r in enumerate(hc["results"]):
            meta = f"{r.get('source_file','')} | {r.get('doc_type','')} {r.get('year','')} {r.get('quarter','')}"
            section = r.get("section_path", "")
            content = r.get("content", "")[:600]
            if r.get("has_table"):
                tables = [
                    f"table: {t.get('cols',0)}col x {t.get('rows',0)}rows"
                    for t in r.get("tables", [])
                ]
                meta += " | " + ", ".join(tables)
            parts.append(
                f"[{i+1}] SOURCE: {meta}\n"
                f"    SECTION: {section}\n"
                f"    TEXT: {content}\n"
            )
    return "\n".join(parts)


def _extract_quarters_from_results(results: List[dict]) -> List[str]:
    """Extract unique quarters from search results."""
    quarters: list[str] = []
    seen = set()
    for r in results:
        q = r.get("quarter", "")
        if q and q != "FY" and q not in seen:
            seen.add(q)
            quarters.append(q)
    return quarters


class QAPipeline:
    """Multi-hop retrieval + LLM synthesis."""

    def __init__(self, llm: LLMClient, searcher: HybridSearcher, collection):
        self.llm = llm
        self.searcher = searcher
        self.collection = collection

    def answer(self, question: str) -> str:
        # --- Step 1: Decompose ---
        print("Step 1: Decomposing question (Multi-Query & Soft Filtering) ...")
        plan = self.llm.chat_json([
            {"role": "user", "content": DECOMPOSE_PROMPT.format(question=question)},
        ])
        hops: list = plan.get("hops", [])
        print(f"  → {len(hops)} hop(s) generated")
        for h in hops:
            print(f"     - queries={h.get('queries',[])}")
            print(f"       filters={h.get('filters',{})}")

        # --- Step 2: Execute hops ---
        print("\nStep 2: Retrieving ...")
        hop_contexts: List[dict] = []
        accumulated_filters: Dict[str, Any] = {}

        for i, hop in enumerate(hops):
            queries = hop.get("queries", [question])
            if isinstance(queries, str):
                queries = [queries]

            filters: dict = hop.get("filters", {})

            for k, v in accumulated_filters.items():
                if k not in filters:
                    filters[k] = v

            hop_results = []
            seen_texts = set()

            print(f"  Hop {i+1} Multi-Query Execution:")
            for q in queries:
                results = self.searcher.search(
                    self.collection, q, top_k=8, where=filters or None
                )
                print(f"     * '{q[:50]}' → {len(results)} chunks")
                for r in results:
                    content = r.get("content", "")
                    if content not in seen_texts:
                        seen_texts.add(content)
                        hop_results.append(r)

            hop_results = hop_results[:15]
            print(f"     → merged to {len(hop_results)} unique chunks")

            hop_contexts.append({
                "hop_queries": queries,
                "filters": filters,
                "results": hop_results,
            })

            if i == 0:
                quarters = _extract_quarters_from_results(hop_results)
                if quarters:
                    accumulated_filters["doc_type"] = "10-Q"
                    print(f"     → cross-hop: found quarters {quarters}")

        # --- Step 3: Synthesize ---
        print("\nStep 3: Synthesizing answer with LLM ...")
        context = _format_context(hop_contexts)
        answer = self.llm.chat([
            {"role": "user", "content": SYNTHESIZE_PROMPT.format(
                context=context,
                question=question,
            )},
        ], temperature=0.3, max_tokens=10000)

        return answer


def main() -> None:
    import argparse
    sys.stdout.reconfigure(encoding='utf-8')

    with open(os.path.join(PROJECT_ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    ap = argparse.ArgumentParser(description="Multi-hop QA (DeepSeek + hybrid search)")
    ap.add_argument("--query", "-q", required=True, help="Question (Chinese or English)")
    args = ap.parse_args()

    # Load embeddings + metadatas
    data_dir = os.path.join(PROJECT_ROOT, "data", "vectordb")
    db_cfg = config.get("chromadb", {})

    print("Loading local embeddings and metadatas...")
    embeddings = np.load(os.path.join(data_dir, "embeddings.npy"))
    with open(os.path.join(data_dir, "metadatas.json"), "r", encoding="utf-8") as f:
        metadatas = json.load(f)

    embedder = build_embedder(config)
    hy_cfg = config.get("hybrid_search", {})

    # Connect to ChromaDB server
    collection_name = db_cfg.get("collection_name", "tesla_financial")
    store = VectorStore(
        "", collection_name,
        mode=db_cfg.get("mode", "http"),
        host=db_cfg.get("host", "localhost"),
        port=db_cfg.get("port", 8000),
    )
    col = store.client.get_collection(collection_name)
    print(f"Connected to ChromaDB: {col.count()} documents")

    searcher = HybridSearcher(
        store=store,
        embedder=embedder,
        embeddings=embeddings,
        metadatas=metadatas,
        kw_weight=hy_cfg.get("kw_weight", 0.3),
        vec_weight=hy_cfg.get("vec_weight", 0.7),
    )

    llm = build_llm_client(config)

    pipeline = QAPipeline(llm, searcher, col)
    print(f"\n{'='*60}")
    print(f"QUESTION: {args.query}")
    print(f"{'='*60}\n")

    answer = pipeline.answer(args.query)

    print(f"\n{'='*60}")
    print("ANSWER")
    print(f"{'='*60}\n")
    print(answer)


if __name__ == "__main__":
    main()
