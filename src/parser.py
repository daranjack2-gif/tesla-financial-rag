"""HTML parser for SEC filings, backed by sec2md.

Uses sec2md.Parser for DOM traversal, page splitting, XBRL TextBlock
continuation, colspan/rowspan table handling, and absolute-positioned
element extraction.  Builds StructuredElement objects directly from the
parsed markdown (rather than sec2md's element_builder) to keep element
granularity compatible with the downstream section_detector and
semantic_chunker.
"""

from __future__ import annotations

import os
import re

from sec2md.parser import Parser as Sec2mdParser

from models import StructuredPage, StructuredElement

# Maximum characters for a single merged element block.
# Keeps elements small enough for the semantic_chunker to sub-split
# when needed (its MAX_CHUNK_TOKENS=1024 ≈ 4096 chars).
_MAX_ELEMENT_CHARS = 2000


# Block that starts with a PART or ITEM header, even if wrapped in markdown bold
# or garbled by OCR letter-spacing (e.g. "I TEM 10.").
_PART_ITEM_BLOCK = re.compile(
    r'^(?:\*{1,3}|\_{1,3})?\s*(?:PART\s+[IVXLC]+|'
    r'I\s*TEM\s+\d{1,2}[A-Z]?)\.?\s+',
    re.IGNORECASE,
)

def _is_heading_block(text: str) -> bool:
    """Check if a markdown block looks like a heading."""
    stripped = text.strip()
    # Markdown heading: # ...
    if stripped.startswith("#"):
        return True
    # Bold-only short line: **Some Title**
    if stripped.startswith("**") and stripped.endswith("**") and len(stripped) <= 200:
        inner = stripped[2:-2].strip()
        if "\n" not in inner:
            return True
    # PART / ITEM header (handles OCR artifacts and markdown bold wrapping)
    if _PART_ITEM_BLOCK.match(stripped):
        return True
    return False


def _is_table_block(text: str) -> bool:
    """Check if a markdown block is a table."""
    lines = text.strip().split("\n")
    if len(lines) < 2:
        return False
    table_lines = [l for l in lines if l.strip().startswith("|")]
    return len(table_lines) >= 2


def _is_list_block(text: str) -> bool:
    """Check if a markdown block is a list."""
    lines = text.strip().split("\n")
    if not lines:
        return False
    list_lines = [l for l in lines if re.match(r"^\s*[-*•]\s", l) or re.match(r"^\s*\d+\.\s", l)]
    return len(list_lines) >= len(lines) * 0.7


_HTML_JUNK_PATTERN = re.compile(r'<(?:p|td|th|table|div|span|tr)\s+style\s*=')

_XBRL_JUNK_PATTERNS = [
    re.compile(r'taxonomy/role/'),           # XBRL taxonomy URLs
    re.compile(r'"xbrltype"\s*:'),            # JSON XBRL type metadata
    re.compile(r'\bdei_Document\b'),           # DEI taxonomy elements
    re.compile(r'\bus-gaap_[A-Z]'),            # US-GAAP taxonomy elements
]


def _is_html_junk(text: str) -> bool:
    """Return True if *text* is unconverted HTML debris from sec2md.

    sec2md occasionally outputs raw HTML (with inline CSS) for embedded
    exhibits and legal attachments.  These blocks contain no usable markdown
    and would only pollute downstream chunks.
    """
    if _HTML_JUNK_PATTERN.search(text):
        return True
    for pat in _XBRL_JUNK_PATTERNS:
        if pat.search(text):
            return True
    return False


# Common English function words — used to distinguish real text from
# UUencoded / Base64 binary debris that sec2md failed to decode.
_MIN_GARBLED_CHARS = 1000
_MIN_LOWERCASE_RATIO = 0.10  # below this → encoded binary, not English prose


def _is_garbled_text(text: str) -> bool:
    """Return True if *text* looks like UUencoded/Base64 binary debris.

    Encoded data (from embedded PDFs, images, XLSX files that sec2md
    failed to decode) has essentially zero lowercase letters.  Real
    English prose is overwhelmingly lowercase.
    """
    if len(text) < _MIN_GARBLED_CHARS:
        return False
    alpha = sum(1 for c in text if c.isalpha())
    if alpha == 0:
        return False  # no letters at all — probably a numeric table
    lower = sum(1 for c in text if c.islower())
    return (lower / alpha) < _MIN_LOWERCASE_RATIO


def _classify_block(text: str) -> str:
    """Classify a markdown block into an element kind."""
    if _is_heading_block(text):
        return "heading"
    if _is_table_block(text):
        return "table"
    if _is_list_block(text):
        return "list"
    return "paragraph"


def _build_elements_from_markdown(
    content: str,
    page_number: int,
    counter: list[int],
) -> list[StructuredElement]:
    """Split page markdown into StructuredElement objects.

    Splits on double-newline boundaries, classifies each block,
    and merges consecutive small non-table blocks.
    """
    if not content.strip():
        return []

    raw_blocks = re.split(r"\n{2,}", content)
    classified: list[tuple[str, str]] = []  # (text, kind)

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
        if _is_html_junk(block):
            continue
        kind = _classify_block(block)
        if kind == "paragraph" and _is_garbled_text(block):
            continue
        classified.append((block, kind))

    if not classified:
        return []

    # Merge small consecutive non-table blocks
    merged: list[tuple[str, str]] = [classified[0]]
    for text, kind in classified[1:]:
        prev_text, prev_kind = merged[-1]
        # Never merge tables, headings, or PART/ITEM blocks into anything
        if (kind in ("table", "heading") or prev_kind in ("table", "heading")
                or _PART_ITEM_BLOCK.match(text.strip())):
            merged.append((text, kind))
        elif len(prev_text) + len(text) + 2 <= _MAX_ELEMENT_CHARS:
            # Merge into previous
            combined_kind = "list" if (prev_kind == "list" or kind == "list") else "paragraph"
            merged[-1] = (prev_text + "\n\n" + text, combined_kind)
        else:
            merged.append((text, kind))

    # Build StructuredElement objects
    elements: list[StructuredElement] = []
    for text, kind in merged:
        counter[0] += 1
        elements.append(StructuredElement(
            id=f"p{page_number}-e{counter[0]:03d}",
            kind=kind,
            content=text,
            page_number=page_number,
        ))

    return elements


def _convert_page(
    page_content: str,
    page_number: int,
    display_page: int | None,
    source_file: str,
    counter: list[int],
) -> StructuredPage:
    """Build a StructuredPage from sec2md markdown content."""
    elements = _build_elements_from_markdown(page_content, page_number, counter)
    return StructuredPage(
        page_number=page_number,
        display_page=display_page,
        content=page_content,
        elements=elements,
        source_file=source_file,
    )


class EnhancedHTMLParser:
    """Parses SEC filing HTML via sec2md, outputs StructuredPage list.

    Keeps the same public interface as before so pipeline.py is unchanged.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.metadata = self._parse_filename_metadata(self.filename)

    # ------------------------------------------------------------------
    # File metadata
    # ------------------------------------------------------------------

    def _parse_filename_metadata(self, filename: str) -> dict:
        year_match = re.search(r"(20\d{2})", filename)
        year = int(year_match.group(1)) if year_match else None
        doc_type = ("10-K" if ("10K" in filename.upper() or "10-K" in filename.upper())
                    else "10-Q")
        quarter = "FY"
        if doc_type == "10-Q":
            q_match = re.search(r"Q([1-3])", filename, re.IGNORECASE)
            quarter = f"Q{q_match.group(1)}" if q_match else "Q"
        return {"year": year, "doc_type": doc_type, "quarter": quarter}

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def parse(self) -> list[StructuredPage]:
        """Parse the HTML file and return a list of StructuredPage objects."""
        with open(self.filepath, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()

        parser = Sec2mdParser(raw)
        sec2md_pages = parser.get_pages(include_elements=False)

        counter = [0]
        result: list[StructuredPage] = []
        for sp in sec2md_pages:
            if not sp.content.strip():
                continue
            result.append(_convert_page(
                sp.content, sp.number, sp.display_page,
                self.filename, counter,
            ))
        return result
