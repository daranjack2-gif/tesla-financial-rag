"""Semantic chunking engine.

Cuts SEC filing content into chunks whose boundaries align with the
document's own section / subsection headings.  Tables are kept as
complete atomic units — they are never split across chunks.

Inspired by sec2md's Chunker (chunker/chunker.py), but uses semantic
boundaries instead of fixed token windows.
"""

from __future__ import annotations

import re
from typing import Optional, List, Dict

from models import (
    StructuredElement, StructuredPage,
    SectionNode, SemanticChunk,
)

MAX_CHUNK_TOKENS = 4096
MIN_CHUNK_TOKENS = 50


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _build_header(
    filename: str,
    metadata: dict,
    section_node: SectionNode,
) -> str:
    """Build a concise embedding header from document metadata and section path."""
    source = filename.replace('.html', '')
    parts: list[str] = [source]

    if metadata.get("doc_type"):
        parts.append(metadata["doc_type"])
    if metadata.get("year"):
        parts.append(str(metadata["year"]))

    section_path = section_node.path()
    if section_path:
        parts.append(section_path)

    return " | ".join(parts)


def chunk_sections(
    pages: list[StructuredPage],
    root: SectionNode,
    metadata: dict,
) -> list[SemanticChunk]:
    """Walk the SectionNode tree and produce SemanticChunk objects.

    Rules:
    - Each subsection node becomes a chunk candidate.
    - If a subsection exceeds MAX_CHUNK_TOKENS, it is sub-split at
      element boundaries (paragraph / table edges).
    - Tables are atomic: they are never split.
    - Chunks smaller than MIN_CHUNK_TOKENS are merged into the previous chunk.
    """
    chunks: list[SemanticChunk] = []
    filename = pages[0].source_file if pages else ""

    _collect_chunks_from_node(
        root, metadata, filename, chunks, counter=[0]
    )

    # Post-processing: merge tiny chunks into the previous one
    chunks = _merge_tiny_chunks(chunks)

    return chunks


def _collect_chunks_from_node(
    node: SectionNode,
    metadata: dict,
    filename: str,
    chunks: list[SemanticChunk],
    counter: list[int],
) -> None:
    """Recursively process node tree, emitting chunks from leaf/subsection nodes."""
    # If this node has direct elements and is a subsection (or item with no subsections),
    # emit chunk(s) from its elements.
    if node.elements and node.level in ("subsection", "item"):
        _emit_chunks(node, metadata, filename, chunks, counter)

    # Recurse into children
    for child in node.children:
        _collect_chunks_from_node(child, metadata, filename, chunks, counter)


def _emit_chunks(
    node: SectionNode,
    metadata: dict,
    filename: str,
    chunks: list[SemanticChunk],
    counter: list[int],
) -> None:
    """Emit one or more chunks from a node's elements."""
    elements = node.elements
    if not elements:
        return

    total_tokens = sum(_estimate_tokens(e.content) for e in elements)

    if total_tokens <= MAX_CHUNK_TOKENS:
        # Whole section fits in one chunk
        chunk = _build_chunk(node, elements, metadata, filename, counter)
        if chunk:
            chunks.append(chunk)
    else:
        # Sub-split large section at element boundaries
        _sub_split(node, elements, metadata, filename, chunks, counter)


def _split_large_element(
    elem: StructuredElement,
    max_tokens: int,
) -> list[StructuredElement]:
    """Split a single oversized non-table element at sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', elem.content)
    max_chars = max_tokens * 4
    sub_elements: list[StructuredElement] = []
    batch: list[str] = []
    batch_chars = 0
    sub_idx = 0

    for sent in sentences:
        if batch and batch_chars + len(sent) > max_chars:
            sub_idx += 1
            sub_elements.append(StructuredElement(
                id=f"{elem.id}-s{sub_idx}",
                kind=elem.kind,
                content=" ".join(batch),
                page_number=elem.page_number,
            ))
            batch = []
            batch_chars = 0
        batch.append(sent)
        batch_chars += len(sent)

    if batch:
        sub_idx += 1
        sub_elements.append(StructuredElement(
            id=f"{elem.id}-s{sub_idx}",
            kind=elem.kind,
            content=" ".join(batch),
            page_number=elem.page_number,
        ))

    return sub_elements


def _sub_split(
    node: SectionNode,
    elements: list[StructuredElement],
    metadata: dict,
    filename: str,
    chunks: list[SemanticChunk],
    counter: list[int],
) -> None:
    """Split a large section into multiple chunks at paragraph/table boundaries.

    Tables are kept as complete units; each sub-split boundary falls *between*
    elements, never through a table.  A single non-table element that exceeds
    MAX_CHUNK_TOKENS is further split at sentence boundaries.
    """
    batch: list[StructuredElement] = []
    batch_tokens = 0

    for elem in elements:
        elem_tokens = _estimate_tokens(elem.content)

        # Oversized non-table element: split at sentence boundaries
        if elem_tokens > MAX_CHUNK_TOKENS and elem.kind != "table":
            if batch:
                chunk = _build_chunk(node, batch, metadata, filename, counter)
                if chunk:
                    chunks.append(chunk)
                batch = []
                batch_tokens = 0

            sub_elements = _split_large_element(elem, MAX_CHUNK_TOKENS)
            for sub_elem in sub_elements:
                sub_tokens = _estimate_tokens(sub_elem.content)
                if batch and batch_tokens + sub_tokens > MAX_CHUNK_TOKENS:
                    chunk = _build_chunk(node, batch, metadata, filename, counter)
                    if chunk:
                        chunks.append(chunk)
                    batch = []
                    batch_tokens = 0
                batch.append(sub_elem)
                batch_tokens += sub_tokens
            continue

        # If adding this element would overflow and we already have content, flush
        if batch and batch_tokens + elem_tokens > MAX_CHUNK_TOKENS:
            chunk = _build_chunk(node, batch, metadata, filename, counter)
            if chunk:
                chunks.append(chunk)
            batch = []
            batch_tokens = 0

        batch.append(elem)
        batch_tokens += elem_tokens

    # Flush remainder
    if batch:
        chunk = _build_chunk(node, batch, metadata, filename, counter)
        if chunk:
            chunks.append(chunk)


def _build_chunk(
    node: SectionNode,
    elements: list[StructuredElement],
    metadata: dict,
    filename: str,
    counter: list[int],
) -> Optional[SemanticChunk]:
    """Build a single SemanticChunk from a list of elements."""
    if not elements:
        return None

    counter[0] += 1

    content = "\n\n".join(e.content for e in elements)
    tokens = _estimate_tokens(content)
    kinds = [e.kind for e in elements]
    has_table = "table" in kinds
    table_count = sum(1 for k in kinds if k == "table")

    # Page range
    pages_set = {e.page_number for e in elements}
    page_range = (min(pages_set), max(pages_set))

    # Build display-page range
    display_pages: set[int] = set()
    display_page_range = None

    # Semantic path
    section_path = node.path()
    part: Optional[str] = None
    item: Optional[str] = None
    section_title: Optional[str] = None
    current: SectionNode | None = node
    while current:
        if current.level == "part" and part is None:
            part = current.heading
        elif current.level == "item" and item is None:
            item = current.heading
        elif current.level == "subsection" and section_title is None:
            section_title = current.heading
        current = current.parent
    if section_title is None and item:
        section_title = item

    # Table metadata
    tables: list[dict] = _collect_table_info(elements)

    # embedding_text
    header = _build_header(filename, metadata, node)
    embedding_text = f"{header}\n\n{content}"

    chunk_id = f"{filename.replace('.html','')}_p{page_range[0]}-{page_range[1]}_ch{counter[0]:03d}"

    return SemanticChunk(
        chunk_id=chunk_id,
        content=content,
        embedding_text=embedding_text,
        tokens=tokens,
        has_table=has_table,
        table_count=table_count,
        source_file=filename,
        doc_type=metadata.get("doc_type", ""),
        year=metadata.get("year", 0),
        quarter=metadata.get("quarter", ""),
        page_range=page_range,
        display_page_range=display_page_range,
        part=part,
        item=item,
        section_title=section_title,
        section_path=section_path,
        element_kinds=kinds,
        tables=tables,
    )


def _collect_table_info(elements: list[StructuredElement]) -> list[dict]:
    """Extract table metadata from a list of elements."""
    tables: list[dict] = []
    prev_elem: Optional[StructuredElement] = None

    for elem in elements:
        if elem.kind == "table":
            caption = elem.table_caption
            if not caption and prev_elem and prev_elem.kind == "heading":
                caption = prev_elem.content.strip()
            rows = max(0, elem.content.strip().count('\n') - 1)
            lines = elem.content.strip().split('\n')
            cols = 0
            if len(lines) >= 2:
                cols = len(lines[0].split('|')) - 2
            tables.append({
                "caption": caption,
                "rows": rows,
                "cols": max(0, cols),
                "element_id": elem.id,
                "page": elem.page_number,
            })
        prev_elem = elem

    return tables


def _merge_tiny_chunks(chunks: list[SemanticChunk]) -> list[SemanticChunk]:
    """Merge chunks smaller than MIN_CHUNK_TOKENS into the previous chunk."""
    if not chunks:
        return chunks

    merged: list[SemanticChunk] = []
    for ch in chunks:
        if merged and ch.tokens < MIN_CHUNK_TOKENS:
            prev = merged[-1]
            prev.content = f"{prev.content}\n\n{ch.content}"
            prev.embedding_text = (prev.embedding_text.split('\n\n', 1)[0] +
                                   f"\n\n{prev.content}")
            prev.tokens = _estimate_tokens(prev.content)
            prev.has_table = prev.has_table or ch.has_table
            prev.table_count += ch.table_count
            prev.page_range = (
                min(prev.page_range[0], ch.page_range[0]),
                max(prev.page_range[1], ch.page_range[1]),
            )
            prev.element_kinds.extend(ch.element_kinds)
            prev.tables.extend(ch.tables)
        else:
            merged.append(ch)

    return merged
