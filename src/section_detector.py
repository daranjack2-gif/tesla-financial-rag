"""Section detection for SEC filings.

Detects PART/ITEM headers and subsection headings from structured elements,
building a hierarchical SectionNode tree mirroring the document's logical
organisation.

Inspired by sec2md's SectionExtractor (section_extractor.py). Extended with
heuristic subsection-heading detection for deeper semantic granularity.
"""

from __future__ import annotations

import re
from typing import Optional, List

from models import StructuredElement, SectionNode

# ---- Regex patterns ---------------------------------------------------------

PART_PATTERN = re.compile(
    r'^\s*PART\s+([IVXLC]+)\.?(?:\s*$|\s+)', re.IGNORECASE
)
ITEM_PATTERN = re.compile(
    r'^\s*ITEM\s+(\d{1,2}[A-Z]?)\.?\s+', re.IGNORECASE
)

# ---- Heading text normalisation ---------------------------------------------

def _normalize_heading_text(text: str) -> str:
    """Strip markdown formatting and fix OCR letter-spacing artifacts.

    SEC filings rendered by sec2md may carry ``**`` bold wrappers and
    letter-spacing splits (``I TEM``, ``LEGA L``) introduced by the
    original HTML.  Normalising before regex matching keeps the PART /
    ITEM patterns simple.
    """
    t = text.strip()
    # Strip markdown bold / italic wrappers
    t = re.sub(r'^\*{1,3}|\*{1,3}$', '', t).strip()
    t = re.sub(r'^_{1,3}|_{1,3}$', '', t).strip()
    # Fix common OCR / letter-spacing artifacts
    t = re.sub(r'\bI\s+TEM\b', 'ITEM', t)
    t = re.sub(r'\bLEGA\s+L\b', 'LEGAL', t)
    return t

# Sentence-start patterns — if content matches one of these it is probably
# a regular sentence, not a section heading.
SENTENCE_STARTS = re.compile(
    r'^(Our|The|We|These|This|In\s+\d{4}|During\s+the|'
    r'As\s+(of|[a-z])|If\s+[a-z]|'
    r'Such|There\s+(is|are|was)|It\s+(is|was)|'
    r'Additionally|Moreover|However|Furthermore|Therefore|'
    r'Pursuant\s+to|In\s+addition|For\s+example|'
    r'None\s+of|No\s+[a-z]|Any\s+[a-z]|Each\s+[a-z]|'
    r'All\s+[a-z]|Other\s+[a-z]|Certain\s+[a-z]|'
    r'Changes\s+in|A\s+[a-z]|'
    r'Note\s+\d|The\s+following|Specifically|Consequently)'
)

# Verb patterns in content suggest it is a sentence, not a noun-phrase heading.
VERB_PATTERN = re.compile(
    r'\b(is|are|was|were|will|has|have|had|can|may|must|should|would|could|'
    r'expects?|believes?|continues?|includes?|provides?|requires?|'
    r'recogni[sz]es?|represents?|recorded|amounted|representing|increased|'
    r'decreased|ended|resulted|reflected)\b'
)

# Clause-number starts, e.g. "(a)", "(b)", "(i)", "1.", "2."
CLAUSE_START = re.compile(r'^[\(（]?\s*[a-z\d]{1,3}\s*[\)）\.]\s+')

# Exhibit patterns to filter out — certifications and XBRL contain no incremental
# RAG value (boilerplate legalese or machine-readable duplicates of earlier data).
FILTERED_EXHIBIT_PATTERN = re.compile(
    r'(?:EX(?:HIBIT)?[-\s]*)?(?:23\.\d|31\.\d|32\.\d|101)',
    re.IGNORECASE,
)

def _is_filtered_exhibit(heading: str) -> bool:
    """Return True if *heading* references EX-23, EX-31, EX-32, or EX-101 exhibits."""
    return bool(FILTERED_EXHIBIT_PATTERN.search(heading))


# ---- Detection logic --------------------------------------------------------

def _is_subsection_heading(elem: StructuredElement, next_elem: Optional[StructuredElement]) -> bool:
    """Return True if *elem* looks like a subsection heading.

    Uses the multi-signal heuristic described in the plan:
      1. length 10-200 chars
      2. no sentence-ending punctuation
      3. not a sentence start (Our, The, We, ...)
      4. no verb pattern
      5. not a clause-number start ((a), (i), 1.)
      6. no table markdown inside (| pipe chars)
      7. not a parenthesised fragment
      8. next element is long text or a table
    """
    text = elem.content.strip()

    # --- Hard exclusions ---

    # Signal 0a: must not contain table markdown (escaped pipe chars)
    if '|' in text:
        return False

    # Signal 0b: must not be an entirely parenthesised fragment
    if text.startswith('(') and text.endswith(')'):
        return False

    # Signal 0c: must not be an obviously numeric / phone line
    if re.match(r'^[\(]?\s*\d[\d\s\-\(\)\+]+$', text):
        return False

    # --- Heuristic signals ---

    # Signal 1: length
    if len(text) < 10 or len(text) > 200:
        return False

    # Signal 2: no sentence-ending punctuation
    if text.endswith(('.', '?', '!', ':', ';')):
        return False

    # Signal 3: not a sentence start
    if SENTENCE_STARTS.match(text):
        return False

    # Signal 4: no verb pattern
    if VERB_PATTERN.search(text):
        return False

    # Signal 5: not a clause-number start
    if CLAUSE_START.match(text):
        return False

    # Signal 6: next element should be long text or table
    if next_elem is None:
        return False
    if next_elem.kind == "table":
        return True
    if next_elem.kind in ("paragraph", "list") and len(next_elem.content) > 50:
        return True
    if next_elem.kind == "heading":
        return False  # two headings in a row — the second is probably the real one

    return True


def _infer_part_for_item(item_num: str, filing_type: str) -> Optional[str]:
    """Map ITEM number to PART for standard filing types."""
    try:
        num = int(re.sub(r'[A-Z]', '', item_num))
    except ValueError:
        return None

    if filing_type == "10-K":
        if 1 <= num <= 4:
            return "PART I"
        elif 5 <= num <= 9:
            return "PART II"
        elif 10 <= num <= 14:
            return "PART III"
        elif 15 <= num <= 16:
            return "PART IV"
    elif filing_type == "10-Q":
        # 10-Q has two parts; PART matches are usually explicit
        return None
    return None


def _is_exhibits_item(item_num: str, filing_type: str) -> bool:
    """Return True if this ITEM is the Exhibits section and should be skipped."""
    try:
        num = int(re.sub(r'[A-Z]', '', item_num))
    except ValueError:
        return False
    if filing_type == "10-K":
        return num in (15, 16)
    if filing_type == "10-Q":
        return num == 6
    return False


# ---- Main API ---------------------------------------------------------------

def detect_sections(
    pages: list["StructuredPage"],
    filing_type: str,
) -> SectionNode:
    """Build a SectionNode tree from structured pages.

    Args:
        pages: Output of EnhancedHTMLParser.parse()
        filing_type: "10-K" or "10-Q"

    Returns:
        Root SectionNode with children organised as PART → ITEM → subsection.
    """
    root = SectionNode(level="root", heading="root")
    current_part: Optional[SectionNode] = None
    current_item: Optional[SectionNode] = None
    current_subsection: Optional[SectionNode] = None
    skip_until_next_heading = False

    # Merge all elements across pages into one ordered stream.
    all_elements: List[StructuredElement] = []
    for page in pages:
        all_elements.extend(page.elements)

    for i, elem in enumerate(all_elements):
        next_elem = all_elements[i + 1] if i + 1 < len(all_elements) else None
        text = elem.content.strip()
        normalized = _normalize_heading_text(text)

        # --- PART header ---
        part_match = PART_PATTERN.match(normalized)
        if part_match and elem.kind in ("heading", "paragraph", "list"):
            skip_until_next_heading = False
            part_label = f"PART {part_match.group(1).upper()}"
            current_part = SectionNode(
                level="part",
                heading=part_label,
                heading_full=part_label,
                parent=root,
                page_start=elem.page_number,
                page_end=elem.page_number,
            )
            root.children.append(current_part)
            current_item = None
            current_subsection = None

            # Check for a trailing ITEM header on the same line / block
            # (e.g. "PART II\n\nITEM 5. ...")
            remainder = normalized[part_match.end():].strip()
            trailing_item = ITEM_PATTERN.match(remainder)
            if trailing_item:
                item_num = trailing_item.group(1).upper()
                if not _is_exhibits_item(item_num, filing_type):
                    tail = remainder[trailing_item.end():].strip().rstrip('.')
                    item_label = f"ITEM {item_num}"
                    item_full = f"{item_label}: {tail}" if tail else item_label
                    current_item = SectionNode(
                        level="item",
                        heading=item_label,
                        heading_full=item_full,
                        parent=current_part,
                        page_start=elem.page_number,
                        page_end=elem.page_number,
                    )
                    current_part.children.append(current_item)
                current_subsection = None
            continue

        # --- ITEM header ---
        item_match = ITEM_PATTERN.match(normalized)
        match_offset = 0
        if not item_match:
            # Handle leading text before ITEM (e.g. "None.\n\nITEM 6.")
            idx = normalized.find('ITEM ')
            if idx > 0:
                item_match = ITEM_PATTERN.match(normalized[idx:])
                match_offset = idx if item_match else 0
        if item_match and elem.kind in ("heading", "paragraph", "list"):
            skip_until_next_heading = False
            item_num = item_match.group(1).upper()

            # Skip entire Exhibits section (ITEM 15 for 10-K, ITEM 6 for 10-Q)
            if _is_exhibits_item(item_num, filing_type):
                # Stop processing — everything after this is exhibits.
                break

            # Extract title — everything on the same "line" after the number
            tail = normalized[match_offset + item_match.end():].strip().rstrip('.')
            item_label = f"ITEM {item_num}"
            item_full = f"{item_label}: {tail}" if tail else item_label

            # Ensure correct PART: infer from item number and switch if needed.
            inferred = _infer_part_for_item(item_num, filing_type)
            if current_part is None and inferred:
                current_part = SectionNode(
                    level="part",
                    heading=inferred,
                    heading_full=inferred,
                    parent=root,
                    page_start=elem.page_number,
                    page_end=elem.page_number,
                )
                root.children.append(current_part)
            elif (inferred and current_part is not None
                  and current_part.heading != inferred):
                # PART transition (e.g., PART I → PART II)
                current_part = SectionNode(
                    level="part",
                    heading=inferred,
                    heading_full=inferred,
                    parent=root,
                    page_start=elem.page_number,
                    page_end=elem.page_number,
                )
                root.children.append(current_part)

            current_item = SectionNode(
                level="item",
                heading=item_label,
                heading_full=item_full,
                parent=current_part or root,
                page_start=elem.page_number,
                page_end=elem.page_number,
            )
            (current_part or root).children.append(current_item)
            current_subsection = None
            continue

        # --- Subsection heading ---
        if _is_subsection_heading(elem, next_elem):
            if _is_filtered_exhibit(text):
                skip_until_next_heading = True
                current_subsection = None
                continue
            skip_until_next_heading = False
            current_subsection = SectionNode(
                level="subsection",
                heading=text,
                heading_full=text,
                parent=current_item or current_part or root,
                page_start=elem.page_number,
                page_end=elem.page_number,
            )
            (current_item or current_part or root).children.append(current_subsection)
            continue

        # --- Content element: attach to deepest active node ---
        if skip_until_next_heading:
            continue
        target = current_subsection or current_item or current_part or root
        target.elements.append(elem)
        if elem.page_number > target.page_end:
            target.page_end = elem.page_number
        if target.page_start == 0 or elem.page_number < target.page_start:
            target.page_start = elem.page_number

    return root


def collect_tables_for_subsection(node: SectionNode) -> list[dict]:
    """Collect table metadata for elements directly under *node*.

    Table captions are derived from the preceding heading element that
    occurs just before the table in the element stream.
    """
    tables: list[dict] = []
    prev_elem: Optional[StructuredElement] = None

    for elem in node.elements:
        if elem.kind == "table":
            caption = elem.table_caption
            if not caption and prev_elem and prev_elem.kind == "heading":
                caption = prev_elem.content.strip()
            rows = elem.content.strip().count('\n')
            cols = len(elem.content.split('\n')[0].split('|')) - 2 if elem.content else 0
            tables.append({
                "caption": caption,
                "rows": max(0, rows - 1),  # subtract separator line
                "cols": max(0, cols),
                "element_id": elem.id,
                "page": elem.page_number,
            })
        prev_elem = elem

    return tables
