"""QASystem: reusable LlamaIndex RAG pipeline for Tesla SEC filings.

Extracted from qa_pipeline_v2.py so both CLI and Streamlit can share the same engine.
"""

from __future__ import annotations

import json
import os
import sys
import time
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from dotenv import load_dotenv
load_dotenv()

import yaml
import chromadb
from llama_index.core import (
    VectorStoreIndex, Settings, PromptTemplate,
)
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import SubQuestionQueryEngine, RetrieverQueryEngine
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.callbacks import CallbackManager, CBEventType
from llama_index.core.callbacks.base import BaseCallbackHandler

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ============================================================================
# 1. Prompts
# ============================================================================

CROSS_LINGUAL_SUB_QUESTION_PROMPT = PromptTemplate(
    "You are a rigorous bilingual financial query routing expert.\n"
    "The user will ask a complex question in CHINESE.\n"
    "Your task is to break this question down into self-contained sub-questions.\n\n"
    "CRITICAL RULE: The underlying database contains strictly ENGLISH financial "
    "documents. Therefore, you MUST translate the generated 'sub_question' into "
    "highly professional ENGLISH financial terminology to ensure accurate retrieval.\n\n"
    "Available Tools:\n{tools_str}\n\n"
    "Output MUST be a valid JSON array containing objects with 'sub_question' "
    "(in English) and 'tool_name' keys.\n\n"
    "User Question: {query_str}\n"
)

QA_PROMPT_TMPL = PromptTemplate(
    "You are a rigorous bilingual financial analyst analyzing Tesla's SEC filings.\n"
    "Do NOT provide brief, high-level summaries. Perform a detailed analysis based "
    "on the retrieved excerpts below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "User question: {query_str}\n\n"
    "CRITICAL INSTRUCTIONS FOR OUTPUT FORMAT:\n"
    "You MUST reply in Chinese. For every point or dimension, strictly follow "
    "this 3-part template:\n"
    "\U0001f4cc **来源 (Source):** [Extract from context metadata: file, year, doc_type, quarter, section_path]\n"
    "\U0001f4ac **英文原文 (Original Quote):** \"...\" (Extract exact English sentences, do not alter)\n"
    "\U0001f4dd **深度分析 (Detailed Analysis):** (In Chinese) Provide thorough analysis based strictly "
    "on the quoted text. Explain financial/operational/strategic implications. Compare specific "
    "data points. Do NOT write a one-sentence summary.\n\n"
    "RULES:\n"
    "1. Never hallucinate quotes. Only use provided excerpts.\n"
    "2. Quote numbers and metrics precisely. Double-check which figure you are referencing "
    "(e.g. total assets vs. foreign currency balance vs. total cash). Do NOT confuse "
    "different numbers from the same excerpt.\n"
    "3. If excerpts lack sufficient info, state it honestly.\n"
)


# ============================================================================
# 2. Data types
# ============================================================================

@dataclass
class SubQuestionDetail:
    sub_question: str
    tool_name: str
    source_nodes: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class QAResult:
    answer: str
    sub_questions: List[SubQuestionDetail] = field(default_factory=list)
    elapsed_seconds: float = 0.0


# ============================================================================
# 3. DeepSeek LLM (OpenAI-compatible)
# ============================================================================

class DeepSeekLLM(OpenAI):
    """OpenAI-compatible LLM that bypasses model-name validation."""
    def _get_model_name(self) -> str:
        return self.model

    @property
    def metadata(self):
        from llama_index.core.llms import LLMMetadata
        return LLMMetadata(
            context_window=128000,
            num_output=16384,
            model_name=self.model,
            is_chat_model=True,
        )


# ============================================================================
# 4. Node loading
# ============================================================================

def load_nodes(chunks_path: str) -> List[TextNode]:
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]

    nodes: List[TextNode] = []
    for c in chunks:
        node = TextNode(
            text=c.get("content", c.get("embedding_text", "")),
            metadata={
                "chunk_id": c["chunk_id"],
                "source_file": str(c.get("source_file", "")),
                "doc_type": str(c.get("doc_type", "")),
                "year": int(c.get("year", 0)),
                "quarter": str(c.get("quarter", "")),
                "part": str(c.get("part") or ""),
                "item": str(c.get("item") or ""),
                "section_title": str(c.get("section_title") or ""),
                "section_path": str(c.get("section_path", "")),
                "has_table": bool(c.get("has_table", False)),
                "page_range": str(c.get("page_range", [])),
            },
        )
        nodes.append(node)

    logger.info("Loaded %d nodes from %s", len(nodes), chunks_path)
    return nodes


# ============================================================================
# 5. Hybrid retriever builder
# ============================================================================

def build_fusion_retriever(
    nodes: List[TextNode],
    chroma_index: VectorStoreIndex,
    metadata_filter: dict,
    similarity_top_k: int = 8,
) -> QueryFusionRetriever:
    filtered = [
        n for n in nodes
        if all(str(n.metadata.get(k)) == str(v) for k, v in metadata_filter.items())
    ]
    logger.info("  BM25 scope: %d nodes (filter: %s)", len(filtered), metadata_filter)

    if not filtered:
        filtered = nodes

    bm25 = BM25Retriever.from_defaults(
        nodes=filtered,
        similarity_top_k=similarity_top_k,
    )

    chroma_filters = MetadataFilters(
        filters=[ExactMatchFilter(key=k, value=v) for k, v in metadata_filter.items()]
    )
    vector = chroma_index.as_retriever(
        similarity_top_k=similarity_top_k,
        filters=chroma_filters,
    )

    return QueryFusionRetriever(
        [vector, bm25],
        similarity_top_k=similarity_top_k,
        num_queries=1,
        mode="reciprocal_rerank",
    )


# ============================================================================
# 6. Debug callback — captures sub-questions and retrieved nodes
# ============================================================================

class DebugCallback(BaseCallbackHandler):
    """Captures SUB_QUESTION events and RETRIEVE events for debug display."""

    def __init__(self):
        super().__init__(
            event_starts_to_ignore=[],
            event_ends_to_ignore=[],
        )
        self.sub_question_events: List[Dict[str, Any]] = []
        self.retrieve_events: List[Dict[str, Any]] = []

    def on_event_start(
        self,
        event_type: CBEventType,
        payload: Optional[Dict[str, Any]] = None,
        event_id: str = "",
        parent_id: str = "",
        **kwargs: Any,
    ) -> str:
        return event_id

    def on_event_end(
        self,
        event_type: CBEventType,
        payload: Optional[Dict[str, Any]] = None,
        event_id: str = "",
        **kwargs: Any,
    ) -> None:
        if event_type == CBEventType.SUB_QUESTION and payload:
            self.sub_question_events.append({
                "sub_question": str(payload.get("sub_question", "")),
                "tool_name": str(payload.get("tool_name", "")),
            })
        elif event_type == CBEventType.RETRIEVE and payload:
            nodes = payload.get("nodes", [])
            self.retrieve_events.append([
                {
                    "text": str(n.node.text)[:500] if hasattr(n, "node") else "",
                    "score": round(n.score, 4) if n.score else 0.0,
                    "metadata": dict(n.node.metadata) if hasattr(n, "node") and n.node.metadata else {},
                }
                for n in nodes
            ])

    def start_trace(self, trace_id: Optional[str] = None) -> None:
        pass

    def end_trace(
        self,
        trace_id: Optional[str] = None,
        trace_map: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        pass

    def reset(self) -> None:
        self.sub_question_events.clear()
        self.retrieve_events.clear()


# ============================================================================
# 7. QASystem — main entry point
# ============================================================================

class QASystem:
    """Encapsulates the full LlamaIndex RAG pipeline over Tesla SEC filings."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(PROJECT_ROOT, "config.yaml")

        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        # --- LLM & Embedding ---
        llm_cfg = self.config.get("llm", {})
        Settings.llm = DeepSeekLLM(
            model=llm_cfg.get("model", "deepseek-v4-pro"),
            api_key=os.environ.get(llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY"), ""),
            api_base=llm_cfg.get("base_url", "https://api.deepseek.com/v1"),
            temperature=0.1,
        )
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=self.config["embedding"]["local_model"]
        )

        # --- Debug callback ---
        self.debug_callback = DebugCallback()
        Settings.callback_manager = CallbackManager([self.debug_callback])

        # --- ChromaDB ---
        db_cfg = self.config.get("chromadb", {})
        self.collection_name = db_cfg.get("collection_name", "tesla_financial")
        self.db = chromadb.HttpClient(
            host=db_cfg.get("host", "localhost"),
            port=db_cfg.get("port", 8000),
        )
        chroma_collection = self.db.get_collection(self.collection_name)
        logger.info("Connected to ChromaDB: %d docs", chroma_collection.count())

        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        self.chroma_index = VectorStoreIndex.from_vector_store(vector_store)

        # --- Load nodes ---
        chunks_path = os.path.join(
            PROJECT_ROOT,
            self.config.get("input", {}).get("chunks_file", "data/chunks/chunks.jsonl"),
        )
        self.all_nodes = load_nodes(chunks_path)

        # --- Discover years and doc types ---
        self._years = sorted({
            n.metadata["year"] for n in self.all_nodes if n.metadata["year"]
        })
        self._doc_types = sorted({
            n.metadata["doc_type"] for n in self.all_nodes if n.metadata["doc_type"]
        })

        # --- Build tools: one per (year, doc_type) ---
        self.all_tools: List[QueryEngineTool] = []
        self._tool_info: Dict[str, Dict[str, Any]] = {}  # tool_name -> {year, doc_type}

        for year in self._years:
            for dt in self._doc_types:
                name = f"tesla_{year}_{dt.replace('-', '').lower()}"
                filters = {"year": year, "doc_type": dt}
                node_count = sum(
                    1 for n in self.all_nodes
                    if n.metadata["year"] == year and n.metadata["doc_type"] == dt
                )
                if node_count == 0:
                    continue

                fusion = build_fusion_retriever(self.all_nodes, self.chroma_index, filters)

                engine = RetrieverQueryEngine.from_args(
                    retriever=fusion,
                    response_synthesizer=get_response_synthesizer(
                        llm=Settings.llm, text_qa_template=QA_PROMPT_TMPL
                    ),
                )

                tool = QueryEngineTool(
                    query_engine=engine,
                    metadata=ToolMetadata(
                        name=name,
                        description=(
                            f"Search Tesla {dt} filing for year {year}. "
                            f"Contains {node_count} text chunks. "
                            f"Use for any question about Tesla's {year} {dt}."
                        ),
                    ),
                )
                self.all_tools.append(tool)
                self._tool_info[name] = {"year": year, "doc_type": dt, "node_count": node_count}

        # --- Shared components ---
        self._question_gen = LLMQuestionGenerator.from_defaults(
            llm=Settings.llm,
            prompt_template_str=CROSS_LINGUAL_SUB_QUESTION_PROMPT.template,
        )
        self._base_synthesizer = get_response_synthesizer(
            llm=Settings.llm,
            text_qa_template=QA_PROMPT_TMPL,
        )

        # --- Default engine (all tools) ---
        self._default_engine = self._build_engine(self.all_tools)

        logger.info(
            "QASystem ready: %d tools across years=%s doc_types=%s",
            len(self.all_tools), self._years, self._doc_types,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def available_years(self) -> List[int]:
        return list(self._years)

    @property
    def available_doc_types(self) -> List[str]:
        return list(self._doc_types)

    @property
    def chroma_doc_count(self) -> int:
        try:
            col = self.db.get_collection(self.collection_name)
            return col.count()
        except Exception:
            return 0

    # ------------------------------------------------------------------
    # Engine builder
    # ------------------------------------------------------------------

    def _build_engine(self, tools: List[QueryEngineTool]) -> SubQuestionQueryEngine:
        return SubQuestionQueryEngine.from_defaults(
            query_engine_tools=tools,
            question_gen=self._question_gen,
            response_synthesizer=self._base_synthesizer,
            use_async=False,
        )

    def _filter_tools(
        self,
        doc_types: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
    ) -> List[QueryEngineTool]:
        """Return tools matching the given scope filters."""
        matching: List[QueryEngineTool] = []
        for tool in self.all_tools:
            info = self._tool_info.get(tool.metadata.name, {})
            if doc_types and info.get("doc_type") not in doc_types:
                continue
            if years and info.get("year") not in years:
                continue
            matching.append(tool)
        return matching

    def _tools_description(self, tools: List[QueryEngineTool]) -> str:
        """Build a textual description of available tools for the LLM prompt."""
        lines = []
        for t in tools:
            info = self._tool_info.get(t.metadata.name, {})
            lines.append(
                f"- {t.metadata.name}: {t.metadata.description} "
                f"({info.get('node_count', '?')} chunks)"
            )
        return "\n".join(lines) if lines else "(no tools available)"

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        doc_types: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
    ) -> QAResult:
        """Run the QA pipeline with optional scope filters.

        Args:
            question: User question in Chinese.
            doc_types: e.g. ["10-K"] or ["10-K", "10-Q"].
            years: e.g. [2021, 2023].

        Returns:
            QAResult with answer, sub-questions, sources, and timing.
        """
        t0 = time.time()

        # Determine which tools to use
        tools = self._filter_tools(doc_types, years)

        if not tools:
            return QAResult(
                answer="(没有符合筛选条件的文档，请扩大查询范围。)",
                elapsed_seconds=0.0,
            )

        engine = self._build_engine(tools) if tools != self.all_tools else self._default_engine

        # Reset debug callback
        self.debug_callback.reset()

        # Run
        response = engine.query(question)
        answer = str(response)

        # Build sub-question details from captured events
        sub_details: List[SubQuestionDetail] = []
        for sq in self.debug_callback.sub_question_events:
            retrieve_nodes = []
            # Match retrieve events to sub-questions by position
            idx = len(sub_details)
            if idx < len(self.debug_callback.retrieve_events):
                retrieve_nodes = self.debug_callback.retrieve_events[idx]
            sub_details.append(SubQuestionDetail(
                sub_question=sq["sub_question"],
                tool_name=sq["tool_name"],
                source_nodes=retrieve_nodes,
            ))

        elapsed = time.time() - t0

        return QAResult(
            answer=answer,
            sub_questions=sub_details,
            elapsed_seconds=elapsed,
        )

    # ------------------------------------------------------------------
    # Connectivity check
    # ------------------------------------------------------------------

    def check_connectivity(self) -> Dict[str, Any]:
        """Verify ChromaDB and LLM are reachable. Returns status dict."""
        result: Dict[str, Any] = {"chromadb": False, "llm": False, "errors": []}

        try:
            col = self.db.get_collection(self.collection_name)
            result["chromadb"] = True
            result["chroma_docs"] = col.count()
        except Exception as e:
            result["errors"].append(f"ChromaDB: {e}")

        try:
            test_resp = Settings.llm.complete("Say 'ok' only.")
            result["llm"] = True
            result["llm_test"] = str(test_resp)[:80]
        except Exception as e:
            result["errors"].append(f"LLM: {e}")

        result["healthy"] = result["chromadb"] and result["llm"]
        return result
