"""Data models for structured financial document parsing and semantic chunking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

ElementKind = Literal["heading", "paragraph", "table", "list", "image"]


@dataclass
class StructuredElement:
    """A single semantic element extracted from the HTML filing."""
    id: str
    kind: ElementKind
    content: str
    page_number: int
    table_caption: Optional[str] = None

    def __repr__(self) -> str:
        preview = self.content[:80].replace('\n', ' ')
        return (f"StructuredElement(id='{self.id}', kind='{self.kind}', "
                f"page={self.page_number}, cap='{self.table_caption}', "
                f"len={len(self.content)})")


@dataclass
class StructuredPage:
    """A single page of the filing with its elements."""
    page_number: int
    display_page: Optional[int]
    content: str
    elements: list[StructuredElement]
    source_file: str

    def __repr__(self) -> str:
        kinds = [e.kind for e in self.elements]
        disp = f" (display={self.display_page})" if self.display_page else ""
        return (f"StructuredPage(page={self.page_number}{disp}, "
                f"elements={len(self.elements)}, kinds={kinds})")


@dataclass
class SectionNode:
    """A node in the document hierarchy tree."""
    level: Literal["root", "part", "item", "subsection"]
    heading: str
    heading_full: Optional[str] = None
    parent: Optional["SectionNode"] = None
    children: list["SectionNode"] = field(default_factory=list)
    elements: list[StructuredElement] = field(default_factory=list)
    page_start: int = 0
    page_end: int = 0

    def path(self) -> str:
        parts: list[str] = []
        node: SectionNode | None = self
        while node and node.level != "root":
            parts.append(node.heading_full or node.heading)
            node = node.parent
        return " > ".join(reversed(parts))

    def source_file(self) -> str:
        for elem in self.elements:
            return ""  # filled by pipeline with metadata
        for child in self.children:
            result = child.source_file()
            if result:
                return result
        return ""

    def __repr__(self) -> str:
        return (f"SectionNode(level='{self.level}', heading='{self.heading}', "
                f"children={len(self.children)}, elements={len(self.elements)})")


@dataclass
class SemanticChunk:
    """A semantically coherent chunk ready for embedding."""
    chunk_id: str
    content: str
    embedding_text: str
    tokens: int
    has_table: bool = False
    table_count: int = 0

    # Source provenance
    source_file: str = ""
    doc_type: str = ""
    year: int = 0
    quarter: str = ""
    page_range: tuple[int, int] = (0, 0)
    display_page_range: Optional[tuple[int, int]] = None

    # Semantic labels
    part: Optional[str] = None
    item: Optional[str] = None
    section_title: Optional[str] = None
    section_path: str = ""
    element_kinds: list[str] = field(default_factory=list)

    # Table metadata
    tables: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "embedding_text": self.embedding_text,
            "tokens": self.tokens,
            "has_table": self.has_table,
            "table_count": self.table_count,
            "source_file": self.source_file,
            "doc_type": self.doc_type,
            "year": self.year,
            "quarter": self.quarter,
            "page_range": list(self.page_range),
            "display_page_range": (list(self.display_page_range)
                                   if self.display_page_range else None),
            "part": self.part,
            "item": self.item,
            "section_title": self.section_title,
            "section_path": self.section_path,
            "element_kinds": self.element_kinds,
            "tables": self.tables,
        }

    def __repr__(self) -> str:
        header = self.section_title or self.item or "N/A"
        return (f"SemanticChunk({self.chunk_id}, '{header}', "
                f"tokens={self.tokens}, pages={self.page_range}, "
                f"tables={self.table_count})")
