"""Streamlit UI for Tesla Financial RAG.

Usage:
    streamlit run src/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
import time
import logging

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.dirname(__file__))
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import streamlit as st
import pandas as pd

from qa_engine import QASystem, PROJECT_ROOT, QAResult

logging.basicConfig(level=logging.WARNING)

# ============================================================================
# Page config
# ============================================================================

st.set_page_config(
    page_title="Tesla Financial RAG",
    page_icon=":chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# CSS
# ============================================================================

st.markdown("""
<style>
.answer-block {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 20px;
    margin: 10px 0;
}
.sub-q-badge {
    display: inline-block;
    background: #e3f2fd;
    color: #1565c0;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.85em;
    margin-right: 6px;
}
.source-card {
    background: #fafafa;
    border-left: 3px solid #4caf50;
    padding: 12px;
    margin: 8px 0;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Session state init
# ============================================================================

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "qa_initialized" not in st.session_state:
    st.session_state.qa_initialized = False
if "init_error" not in st.session_state:
    st.session_state.init_error = None


# ============================================================================
# QASystem loader (cached)
# ============================================================================

@st.cache_resource
def get_qa_system() -> QASystem | None:
    """Initialize and cache the QASystem. Returns None on failure."""
    try:
        qa = QASystem(os.path.join(PROJECT_ROOT, "config.yaml"))
        return qa
    except Exception as e:
        st.session_state.init_error = str(e)
        return None


# ============================================================================
# Render helpers
# ============================================================================

def render_answer(answer: str):
    """Render the QA answer with formatting."""
    st.markdown("### :pencil: 最终答案")
    st.markdown(answer)


def render_sources(result: QAResult):
    """Render source citations from sub-question details."""
    if not result.sub_questions:
        return

    st.markdown("### :bookmark: 引用来源")
    for i, sq in enumerate(result.sub_questions, 1):
        with st.expander(f"来源 {i}: [{sq.tool_name}] {sq.sub_question[:80]}...", expanded=False):
            st.markdown(f"**子问题 (EN):** {sq.sub_question}")
            st.markdown(f"**匹配工具:** `{sq.tool_name}`")

            if sq.source_nodes:
                for j, node in enumerate(sq.source_nodes, 1):
                    score = node.get("score", 0)
                    meta = node.get("metadata", {})
                    text = node.get("text", "")

                    st.markdown(f"**片段 {j}** (score: {score:.4f})")
                    st.markdown(
                        f"`{meta.get('source_file', '?')}` | "
                        f"Year {meta.get('year', '?')} | "
                        f"{meta.get('doc_type', '?')} | "
                        f"{meta.get('section_path', '?')[:100]}"
                    )
                    st.markdown(f'<div class="source-card">{text[:1000]}</div>',
                                unsafe_allow_html=True)
                    if j < len(sq.source_nodes):
                        st.markdown("---")
            else:
                st.caption("(未捕获到检索片段 — 开启调试模式以启用捕获)")


def render_debug(result: QAResult):
    """Render debug information panel."""
    st.markdown("### :mag: 检索调试信息")
    st.markdown(f"**耗时:** {result.elapsed_seconds:.1f}s")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("子问题数", len(result.sub_questions))
    with col2:
        tools_used = list({sq.tool_name for sq in result.sub_questions})
        st.metric("使用工具数", len(tools_used))

    # Sub-questions table
    if result.sub_questions:
        st.markdown("**子问题分解:**")
        rows = []
        for i, sq in enumerate(result.sub_questions, 1):
            nodes_count = len(sq.source_nodes)
            rows.append({
                "#": i,
                "Sub-Question (EN)": sq.sub_question[:120] + ("..." if len(sq.sub_question) > 120 else ""),
                "Tool": sq.tool_name,
                "Retrieved": nodes_count,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Per-sub-question retrieval scores
    for i, sq in enumerate(result.sub_questions, 1):
        if sq.source_nodes:
            with st.expander(f"子问题 {i} 检索结果 ({len(sq.source_nodes)} chunks)", expanded=False):
                score_data = []
                for j, node in enumerate(sq.source_nodes):
                    meta = node.get("metadata", {})
                    score_data.append({
                        "Rank": j + 1,
                        "Score": node.get("score", 0),
                        "Source": str(meta.get("source_file", "")),
                        "Section": str(meta.get("section_path", ""))[:80],
                        "Text Preview": node.get("text", "")[:150],
                    })
                st.dataframe(pd.DataFrame(score_data), use_container_width=True, hide_index=True)


# ============================================================================
# Main UI
# ============================================================================

def main():
    st.title("Tesla Financial RAG")
    st.caption("AI-powered Q&A over Tesla SEC filings — SubQuestionQueryEngine + Hybrid BM25+Vector Retrieval")

    # --- Sidebar ---
    with st.sidebar:
        st.header(":gear: 配置")

        st.subheader("查询范围")
        scope = st.radio(
            "选择要查询的文档类型",
            options=["所有文档", "仅 10-K", "仅 10-Q", "自定义"],
            index=0,
        )

        doc_types = None
        years = None

        if scope == "仅 10-K":
            doc_types = ["10-K"]
        elif scope == "仅 10-Q":
            doc_types = ["10-Q"]
        elif scope == "自定义":
            qa = get_qa_system()
            if qa:
                years = st.multiselect(
                    "年份",
                    options=qa.available_years,
                    default=None,
                    placeholder="选择年份...",
                )
                doc_types = st.multiselect(
                    "文档类型",
                    options=qa.available_doc_types,
                    default=None,
                    placeholder="选择文档类型...",
                )
                if not years:
                    years = None
                if not doc_types:
                    doc_types = None
                if years is None and doc_types is None:
                    st.caption("未选择任何筛选条件时将查询所有文档。")
            else:
                st.caption("初始化QASystem后可自定义筛选。")

        st.markdown("---")
        show_debug = st.checkbox("显示调试信息", value=False,
                                 help="显示子问题分解、检索分数等调试详情")

    # --- Init QASystem ---
    with st.spinner("正在初始化 QASystem ..."):
        qa = get_qa_system()

    if qa is None:
        st.error("### QASystem 初始化失败")
        error_msg = st.session_state.init_error or "未知错误"
        st.error(f"**错误详情:** {error_msg}")

        st.markdown("""
        **请检查:**
        1. ChromaDB 服务器是否已启动: `python run_server.py`
        2. `config.yaml` 中的 `chromadb.host` 和 `chromadb.port` 是否正确
        3. `DEEPSEEK_API_KEY` 是否已设置
        4. chunks 数据是否已索引: `python src/index_pipeline.py`
        """)

        if st.button(":repeat: 重试初始化"):
            st.cache_resource.clear()
            st.rerun()
        return

    if not st.session_state.qa_initialized:
        st.session_state.qa_initialized = True

    # Status bar
    with st.sidebar:
        st.markdown("---")
        try:
            doc_count = qa.chroma_doc_count
            st.success(f":white_check_mark: ChromaDB: {doc_count} docs")
        except Exception:
            st.error(":x: ChromaDB 未连接")

        st.caption(f"年份: {', '.join(map(str, qa.available_years))}")
        st.caption(f"文档类型: {', '.join(qa.available_doc_types)}")
        st.caption(f"工具数: {len(qa.all_tools)}")

    # --- Main input ---
    st.markdown("### :thinking_face: 输入问题")
    question = st.text_area(
        "用中文输入关于 Tesla SEC 文件的问题",
        placeholder="例如: 比较2021年10-K和2023年10-K中关于中国市场风险的描述变化...",
        height=100,
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        submit = st.button(":rocket: 提交问题", type="primary", use_container_width=True)

    # --- Query execution ---
    if submit and question.strip():
        with st.spinner("正在分析问题并检索文档..."):
            try:
                result = qa.query(
                    question=question.strip(),
                    doc_types=doc_types,
                    years=years,
                )
                st.session_state.last_result = result
            except Exception as e:
                st.error(f"查询失败: {type(e).__name__}: {e}")
                import traceback
                with st.expander("错误详情"):
                    st.code(traceback.format_exc())
                return

    # --- Display results ---
    result = st.session_state.last_result
    if result is None:
        st.info("请输入问题并点击提交。")
        # Show example questions
        with st.expander(":bulb: 示例问题 (点击展开)"):
            examples = [
                "比较2021年10-K和2023年10-K中关于中国市场风险的描述变化",
                "提取并计算2023年各季度10-Q中能源存储部署量（Energy storage deployed, MWh）的总和",
                "2020年到2023年，特斯拉在风险因素中关于半导体短缺的描述经历了怎样的变化？",
                "2022年各季度中，哪个季度的保修准备金（Provision for warranty）最高？具体原因是什么？",
            ]
            for ex in examples:
                st.markdown(f"- {ex}")
        return

    st.markdown("---")
    render_answer(result.answer)

    if result.sub_questions:
        st.markdown("---")
        render_sources(result)

    if show_debug:
        st.markdown("---")
        render_debug(result)


if __name__ == "__main__":
    main()
