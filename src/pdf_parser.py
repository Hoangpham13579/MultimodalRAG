"""PDF parsing with PyMuPDF — extracts text, tables, and figures.

Extraction strategies
---------------------
- **Figures** (caption-based): detect "Fig. N" / "Figure N:" captions,
  locate the visual element *above* the caption, render as PNG.
- **Tables** (caption-based): detect "Table N" captions, locate the table
  body *below* the caption, render as PNG.
- **Embedded-image fallback**: for documents without standard figure
  captions, extract large embedded images directly.
- **Text-table fallback**: for documents without table captions, extract
  table content as plain text via PyMuPDF's built-in table finder.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import fitz  # PyMuPDF

# ===================================================================
# Regex patterns
# ===================================================================

# Figure captions ---------------------------------------------------
_FIG_CAPTION_STRICT_RE = re.compile(r"^\(?[a-z]?\)?\s*(Fig\.\s*\d+[.:]|Figure\s*\d+\s*[:.–—])", re.IGNORECASE,)
_FIG_CAPTION_RELAXED_RE = re.compile(r"^\(?[a-z]?\)?\s*Fig\.\s*\d+\s", re.IGNORECASE,)
_FIG_NUM_RE = re.compile(r"(\d+)")
_FIG_RELAXED_MAX_LEN = 500

# Table captions ----------------------------------------------------
_TAB_CAPTION_RE = re.compile(r"^Table\s*\d+\s*[:.–—\s]", re.IGNORECASE)
# Stricter variant for line-level fallback: require punctuation OR
# exclude lines that start with common inline-reference words.
_TAB_CAPTION_LINE_RE = re.compile(r"^Table\s*\d+\s*[:.–—]", re.IGNORECASE)
_TAB_INLINE_REF_RE = re.compile(
    r"^Table\s*\d+\s+"
    r"(?:shows?|in\b|is\b|also|has|lists?|was|were|are|can|will|gives?"
    r"|contains?|presents?|includes?|summarizes?|compares?|reports?"
    r"|describes?|See\b|and\b)",
    re.IGNORECASE,
)
_TAB_CAPTION_ROMAN_RE = re.compile(
    r"^TABLE\s+([IVXLC]+)(?:\s+|[:.–—])", re.IGNORECASE,
)
_TAB_CAPTION_ROMAN_EOL_RE = re.compile(
    r"^TABLE\s+([IVXLC]+)\s*$", re.IGNORECASE,
)
_TAB_INLINE_REF_ROMAN_RE = re.compile(
    r"^TABLE\s+[IVXLC]+\s+"
    r"(?:shows?|in\b|is\b|also|has|lists?|was|were|are|can|will|gives?"
    r"|contains?|presents?|includes?|summarizes?|compares?|reports?"
    r"|describes?|See\b|and\b)",
    re.IGNORECASE,
)

# Alphanumeric table captions (Table B1, Table A.2, Table S1, etc.)
_TAB_CAPTION_ALNUM_RE = re.compile(
    r"^Table\s+([A-Z]\.?\d+)\s*[:.–—\s]", re.IGNORECASE,
)
_TAB_CAPTION_ALNUM_EOL_RE = re.compile(
    r"^Table\s+([A-Z]\.?\d+)\s*$", re.IGNORECASE,
)
_TAB_INLINE_REF_ALNUM_RE = re.compile(
    r"^Table\s+[A-Z]\.?\d+\s+"
    r"(?:shows?|in\b|is\b|also|has|lists?|was|were|are|can|will|gives?"
    r"|contains?|presents?|includes?|summarizes?|compares?|reports?"
    r"|describes?|See\b|and\b)",
    re.IGNORECASE,
)

_TAB_NUM_RE = re.compile(r"Table\s*(\d+)", re.IGNORECASE)
_TAB_NUM_ALNUM_RE = re.compile(r"Table\s+([A-Z]\.?\d+)", re.IGNORECASE)
_TAB_CAPTION_MAX_LEN = 500

_ROMAN_MAP = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _roman_to_int(s: str) -> int:
    """Convert a Roman numeral string to an integer."""
    s = s.upper()
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_MAP.get(ch, 0)
        if val < prev:
            total -= val
        else:
            total += val
        prev = val
    return total


# ===================================================================
# Low-level helpers
# ===================================================================

def _extract_block_text(block: Dict) -> str:
    """Concatenate all span texts in a dict-style text block."""
    parts: list[str] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            parts.append(span.get("text", ""))
    return "".join(parts).strip()


def _is_figure_caption(text: str) -> bool:
    if _FIG_CAPTION_STRICT_RE.match(text):
        return True
    if len(text) <= _FIG_RELAXED_MAX_LEN and _FIG_CAPTION_RELAXED_RE.match(text):
        return True
    return False


def _figure_number(text: str) -> Optional[str]:
    clean = re.sub(r"^\([a-z]\)\s*", "", text)
    m = _FIG_NUM_RE.search(clean)
    return m.group(1) if m else None


# Positive patterns: match actual table captions
_TAB_POSITIVE_RES = [
    _TAB_CAPTION_RE,
    _TAB_CAPTION_ROMAN_RE,
    _TAB_CAPTION_ROMAN_EOL_RE,
    _TAB_CAPTION_ALNUM_RE,
    _TAB_CAPTION_ALNUM_EOL_RE,
]
# Negative patterns: reject inline references like "Table 1 shows …"
_TAB_NEGATIVE_RES = [
    _TAB_INLINE_REF_RE,
    _TAB_INLINE_REF_ROMAN_RE,
    _TAB_INLINE_REF_ALNUM_RE,
]


def _is_table_caption(text: str, *, strict: bool = False) -> bool:
    """Detect whether *text* is a table caption.

    When *strict* is True, also matches the line-level punctuation
    pattern (``_TAB_CAPTION_LINE_RE``) — used for individual-line
    fallback inside merged text blocks.
    """
    if len(text) > _TAB_CAPTION_MAX_LEN:
        return False
    if any(p.match(text) for p in _TAB_NEGATIVE_RES):
        return False
    if strict and _TAB_CAPTION_LINE_RE.match(text):
        return True
    return any(p.match(text) for p in _TAB_POSITIVE_RES)


def _is_table_caption_strict(text: str) -> bool:
    """Convenience wrapper: strict table-caption check for line-level fallback."""
    return _is_table_caption(text, strict=True)


def _table_number(text: str) -> Optional[str]:
    m = _TAB_NUM_RE.search(text)
    if m:
        return m.group(1)
    m = _TAB_CAPTION_ROMAN_RE.match(text)
    if m:
        return str(_roman_to_int(m.group(1)))
    m = _TAB_CAPTION_ROMAN_EOL_RE.match(text)
    if m:
        return str(_roman_to_int(m.group(1)))
    m = _TAB_NUM_ALNUM_RE.search(text)
    if m:
        return m.group(1)
    return None


def _is_compact_drawing(rect: fitz.Rect, page_rect: fitz.Rect) -> bool:
    """True if a drawing looks like a figure/table element, not a border."""
    if rect.height < 2 or rect.width < 2:
        return False
    return rect.height <= page_rect.height * 0.9


def _caption_column(
    bbox: Tuple[float, float, float, float], page_width: float,
) -> str:
    """Return 'L', 'R', or 'full' based on the caption's horizontal position."""
    cx = (bbox[0] + bbox[2]) / 2
    if bbox[2] - bbox[0] > page_width * 0.6:
        return "full"
    if cx < page_width * 0.45:
        return "L"
    if cx > page_width * 0.55:
        return "R"
    return "full"


def _column_x_bounds(
    column: str, page_rect: fitz.Rect,
) -> Tuple[float, float]:
    """Return (x_min, x_max) search bounds for a column."""
    mid = page_rect.width / 2
    if column == "L":
        return (page_rect.x0, page_rect.x0 + mid + 20)
    if column == "R":
        return (page_rect.x0 + mid - 20, page_rect.x1)
    return (page_rect.x0, page_rect.x1)


def _render_clip(page: fitz.Page, clip: fitz.Rect, dpi: int = 200) -> bytes:
    """Render a page region to PNG bytes."""
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, clip=clip)
    return pix.tobytes("png")


def _save_image(
    img_bytes: bytes, filename: str, image_dir: Optional[Path],
) -> Optional[str]:
    """Write *img_bytes* to *image_dir/filename*; return the path string."""
    if image_dir is None:
        return None
    image_dir.mkdir(parents=True, exist_ok=True)
    path = image_dir / filename
    path.write_bytes(img_bytes)
    return str(path)


# ===================================================================
# Unified caption finder & document scanner
# ===================================================================

def _find_captions(
    page: fitz.Page,
    predicate: Callable[[str], bool],
    number_fn: Callable[[str], Optional[str]],
    num_key: str,
    line_predicate: Optional[Callable[[str], bool]] = None,
) -> List[Dict[str, Any]]:
    """Find captions on a page matching *predicate* and extract their number.

    When a block's full text doesn't match, individual lines within the
    block are checked — this handles cases where a caption is merged with
    preceding content (e.g. footnotes) in the same text block.
    *line_predicate*, when given, is used instead of *predicate* for line-
    level matching (typically a stricter check to avoid inline references).
    """
    line_pred = line_predicate or predicate
    captions: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        text = _extract_block_text(block)

        # First try the whole block text
        if predicate(text):
            num = number_fn(text)
            if num is not None and num not in seen:
                seen.add(num)
                captions.append({
                    num_key: num,
                    "caption_text": text,
                    "bbox": tuple(block["bbox"]),
                })
            continue

        # Fallback: check each line in the block individually
        for line in block.get("lines", []):
            line_text = "".join(
                span.get("text", "") for span in line.get("spans", [])
            ).strip()
            if not line_text or not line_pred(line_text):
                continue
            num = number_fn(line_text)
            if num is None or num in seen:
                continue
            seen.add(num)
            # Use the line's y-bounds but the block's x-bounds so
            # that column detection sees the full caption width
            # (important when the caption description wraps across
            # the full page width but the matched line is short).
            line_bbox = line.get("bbox", block["bbox"])
            block_bbox = block["bbox"]
            merged_bbox = (
                min(line_bbox[0], block_bbox[0]),
                line_bbox[1],
                max(line_bbox[2], block_bbox[2]),
                line_bbox[3],
            )
            captions.append({
                num_key: num,
                "caption_text": line_text,
                "bbox": merged_bbox,
            })
    return captions


def _find_figure_captions(page: fitz.Page) -> List[Dict[str, Any]]:
    return _find_captions(page, _is_figure_caption, _figure_number, "fig_num")


def _find_table_captions(page: fitz.Page) -> List[Dict[str, Any]]:
    return _find_captions(
        page, _is_table_caption, _table_number, "tab_num",
        line_predicate=_is_table_caption_strict,
    )


def _doc_has_captions(
    doc: fitz.Document,
    predicate: Callable[[str], bool],
    line_predicate: Optional[Callable[[str], bool]] = None,
) -> bool:
    """Scan the entire PDF for at least one matching caption."""
    line_pred = line_predicate or predicate
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            if predicate(_extract_block_text(block)):
                return True
            # Check individual lines for merged blocks
            for line in block.get("lines", []):
                line_text = "".join(
                    span.get("text", "") for span in line.get("spans", [])
                ).strip()
                if line_text and line_pred(line_text):
                    return True
    return False


# ===================================================================
# Table geometry helpers
# ===================================================================

def _find_page_tables(page: fitz.Page) -> list:
    """Run ``find_tables()`` once for a page; return detected tables."""
    try:
        return list(page.find_tables().tables)
    except Exception:
        return []


def _match_caption_to_table(
    page_tables: list,
    caption_bbox: Tuple[float, float, float, float],
    column: str,
    page_rect: fitz.Rect,
    y_ceiling: float = 0.0,
    y_floor: float = 0.0,
    max_gap: float = 80.0,
) -> Optional[Tuple[Tuple[float, float, float, float], str]]:
    """Match a caption to the nearest ``find_tables()`` result(s).

    Returns ``(merged_bbox, direction)`` where *direction* is ``"below"``
    or ``"above"``, or ``None`` if no table is close enough.  Multiple
    tables at a similar Y position (side-by-side sub-tables) are merged.
    *max_gap* rejects matches whose closest edge is further than this
    distance from the caption.
    """
    cap_y0 = caption_bbox[1]
    cap_y1 = caption_bbox[3]
    x_lo, x_hi = _column_x_bounds(column, page_rect)

    below: List[Tuple[float, ...]] = []
    above: List[Tuple[float, ...]] = []

    for tab in page_tables:
        tx0, ty0, tx1, ty1 = tab.bbox
        tab_cx = (tx0 + tx1) / 2
        if tab_cx < x_lo or tab_cx > x_hi:
            continue

        if ty0 >= cap_y1 - 10:            # table below caption
            if y_ceiling > 0 and ty0 > y_ceiling:
                continue
            below.append(tab.bbox)
        elif ty1 <= cap_y0 + 10:           # table above caption
            if y_floor > 0 and ty1 < y_floor:
                continue
            above.append(tab.bbox)
        else:                              # overlapping
            below.append(tab.bbox)

    # Discard matches that are too far from the caption.
    if below:
        closest_below = min(b[1] for b in below) - cap_y1
        if closest_below > max_gap:
            below = []
    if above:
        closest_above = cap_y0 - max(b[3] for b in above)
        if closest_above > max_gap:
            above = []

    def _merge(bboxes: list) -> Tuple[float, float, float, float]:
        return (
            min(b[0] for b in bboxes),
            min(b[1] for b in bboxes),
            max(b[2] for b in bboxes),
            max(b[3] for b in bboxes),
        )

    if below and above:
        # Prefer the direction whose closest table is nearer to the caption
        below_dist = min(b[1] for b in below) - cap_y1
        above_dist = cap_y0 - max(b[3] for b in above)
        if above_dist <= below_dist:
            return (_merge(above), "above")
        return (_merge(below), "below")
    if below:
        return (_merge(below), "below")
    if above:
        return (_merge(above), "above")
    return None


def _find_table_bottom_rule(
    page: fitz.Page,
    cap_y1: float,
    y_ceiling: float,
    column: str,
) -> Optional[float]:
    """Return the Y of the lowest horizontal rule below *cap_y1*.

    Horizontal rules (thin, wide drawings) typically mark table borders.
    Returns ``None`` when no qualifying rule is found.
    """
    page_rect = page.rect
    x_lo, x_hi = _column_x_bounds(column, page_rect)
    col_width = x_hi - x_lo

    rules_y: list[float] = []
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if r.height >= 3:
            continue
        if r.width < col_width * 0.25:
            continue
        if r.y0 < cap_y1 - 5:
            continue
        if y_ceiling > 0 and r.y0 > y_ceiling:
            continue
        # Use centre-based column check to avoid leaking rules
        # from adjacent columns.
        rule_cx = (r.x0 + r.x1) / 2
        if rule_cx <= x_lo or rule_cx >= x_hi:
            continue
        rules_y.append(r.y0)

    return max(rules_y) if rules_y else None


# ===================================================================
# Text extraction
# ===================================================================

def _page_text_blocks(page: fitz.Page) -> List[Dict[str, Any]]:
    """Extract text blocks from a page, filtering out very short noise."""
    blocks: List[Dict[str, Any]] = []
    for block in page.get_text("blocks"):
        if block[6] != 0:
            continue
        text = block[4].strip()
        if len(text) < 3:
            continue
        blocks.append({"type": "text", "text": text, "page_idx": page.number})
    return blocks


# ===================================================================
# Table text extraction helper
# ===================================================================

def _extract_table_text_in_clip(
    page: fitz.Page,
    clip: fitz.Rect,
) -> str:
    """Extract text from ``find_tables()`` results that overlap *clip*.

    Returns pipe-delimited rows (header | col | col) or empty string.
    """
    try:
        tab_finder = page.find_tables()
    except Exception:
        return ""

    all_rows: List[str] = []
    for tab in tab_finder.tables:
        tx0, ty0, tx1, ty1 = tab.bbox
        # Check if table overlaps with the clip rect
        if tx1 < clip.x0 or tx0 > clip.x1 or ty1 < clip.y0 or ty0 > clip.y1:
            continue
        try:
            rows = tab.extract()
        except Exception:
            continue
        if not rows:
            continue
        for row in rows:
            all_rows.append(" | ".join(str(c) if c else "" for c in row))
    return "\n".join(all_rows).strip()


def _extract_clip_raw_text(
    page: fitz.Page,
    clip: fitz.Rect,
    exclude_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> str:
    """Extract all text within a clip region via ``get_text``.

    When *exclude_bbox* is given (e.g. the caption area), text from that
    sub-region is removed to avoid duplication.
    """
    text = page.get_text("text", clip=clip).strip()
    if exclude_bbox and text:
        ex_clip = fitz.Rect(exclude_bbox)
        # Only exclude if the bbox is inside the clip
        if clip.intersects(ex_clip):
            ex_text = page.get_text("text", clip=ex_clip).strip()
            if ex_text:
                text = text.replace(ex_text, "", 1).strip()
    return text




# ===================================================================
# Table extraction
# ===================================================================

def _page_tables(page: fitz.Page) -> List[Dict[str, Any]]:
    """Fallback: extract tables as plain text via PyMuPDF's table finder."""
    tables: List[Dict[str, Any]] = []
    try:
        tab_finder = page.find_tables()
    except Exception:
        return tables
    for tab in tab_finder.tables:
        try:
            rows = tab.extract()
        except Exception:
            continue
        if not rows:
            continue
        header_str = " | ".join(str(c) if c else "" for c in rows[0])
        body_lines = [
            " | ".join(str(c) if c else "" for c in row) for row in rows[1:]
        ]
        tables.append({
            "type": "table",
            "table_caption": "",
            "table_body": f"{header_str}\n{chr(10).join(body_lines)}".strip(),
            "table_footnote": "",
            "page_idx": page.number,
        })
    return tables


def _page_table_images_fallback(
    page: fitz.Page,
    image_dir: Optional[Path],
    doc_id: str,
    dpi: int = 200,
    padding: float = 5.0,
) -> List[Dict[str, Any]]:
    """Render ``find_tables()`` results as PNG images (no captions needed).

    Used for documents that lack standard "Table N:" captions but still
    contain tabular data detectable by PyMuPDF's table finder.
    """
    page_tables = _find_page_tables(page)
    if not page_tables:
        return []

    page_rect = page.rect
    tables: List[Dict[str, Any]] = []

    for idx, tab in enumerate(page_tables, start=1):
        # Require at least 2 rows to be a real table (filter noise)
        try:
            rows = tab.extract()
        except Exception:
            rows = []
        if len(rows) < 2:
            continue

        # Reject tables where most cells are empty/None (likely chart noise).
        total_cells = sum(len(row) for row in rows)
        non_empty = sum(
            1 for row in rows for cell in row
            if cell is not None and str(cell).strip()
        )
        if total_cells > 0 and non_empty / total_cells < 0.45:
            continue
        # Require at least 2 columns.
        if rows and max(len(row) for row in rows) < 2:
            continue

        tx0, ty0, tx1, ty1 = tab.bbox
        clip = fitz.Rect(
            max(page_rect.x0, tx0 - padding),
            max(page_rect.y0, ty0 - padding),
            min(page_rect.x1, tx1 + padding),
            min(page_rect.y1, ty1 + padding),
        )
        # Skip very small detections (likely noise)
        if clip.width < 100 or clip.height < 30:
            continue

        img_bytes = _render_clip(page, clip, dpi=dpi)
        filename = f"{doc_id}_tab_p{page.number}_{idx}.png"
        img_path = _save_image(img_bytes, filename, image_dir)

        # Extract text from the table cells
        body_text = ""
        try:
            extracted = tab.extract()
            if extracted:
                body_text = "\n".join(
                    " | ".join(str(c) if c else "" for c in row)
                    for row in extracted
                ).strip()
        except Exception:
            pass

        # Fallback: raw text from clip when tab.extract() gives little
        if not body_text or len(body_text) < 20:
            raw_text = _extract_clip_raw_text(page, clip)
            if len(raw_text) > len(body_text or ""):
                body_text = raw_text

        tables.append({
            "type": "table",
            "table_caption": "",
            "table_body": body_text,
            "table_footnote": "",
            "img_path": img_path,
            "page_idx": page.number,
            "metadata": {
                "table_number": f"p{page.number}_{idx}",
                "width": int(clip.width),
                "height": int(clip.height),
                "ext": "png",
                "dpi": dpi,
            },
        })
    return tables


def _table_clip_rect(
    page: fitz.Page,
    caption_bbox: Tuple[float, float, float, float],
    padding: float = 5.0,
    y_ceiling: float = 0.0,
    column: str = "full",
    table_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> fitz.Rect:
    """Clip rectangle for a table *below* its caption.

    Resolution order:
    1. *table_bbox* from ``find_tables()`` — use directly.
    2. Horizontal rules — limit content to the ruled area.
    3. Fallback — original scan of drawings / images / text blocks.
    """
    cap_x0, cap_y0, cap_x1, cap_y1 = caption_bbox
    page_rect = page.rect
    x_lo, x_hi = _column_x_bounds(column, page_rect)

    def in_col(r: fitz.Rect) -> bool:
        return r.x0 < x_hi and r.x1 > x_lo

    def in_col_strict(r: fitz.Rect) -> bool:
        """Require the block's horizontal centre to sit inside the column.

        This prevents left-column text blocks whose right edge barely
        crosses the column boundary from being included in a right-column
        (or vice-versa) table clip.
        """
        if column == "full":
            return in_col(r)
        cx = (r.x0 + r.x1) / 2
        return x_lo <= cx <= x_hi

    # --- Strategy 1: find_tables() bbox --------------------------------
    if table_bbox is not None:
        tx0, ty0, tx1, ty1 = table_bbox
        # Extend downward: check for text blocks just below the
        # find_tables() bbox that are likely continuation rows (e.g.
        # "Total" rows missed by the table finder).
        extend_bottom = ty1
        changed = True
        while changed:
            changed = False
            for tb in page.get_text("blocks"):
                if tb[6] != 0:
                    continue
                bx0, by0, bx1, by1 = tb[:4]
                block_text = tb[4].strip() if len(tb) > 4 else ""
                # Skip long paragraph blocks — they are not table rows.
                if len(block_text) > 200:
                    continue
                if (by0 >= extend_bottom - 2
                        and by0 <= extend_bottom + 8
                        and bx0 >= tx0 - 20
                        and bx1 <= tx1 + 20):
                    extend_bottom = max(extend_bottom, by1)
                    changed = True
        if y_ceiling > 0:
            extend_bottom = min(extend_bottom, y_ceiling)
        # Don't constrain by column — find_tables() bbox is authoritative.
        left = min(tx0, cap_x0)
        right = max(tx1, cap_x1)
        # Expand horizontal bounds using h-rules in the table Y range.
        for d in page.get_drawings():
            r = fitz.Rect(d["rect"])
            if r.height >= 3 or r.width < 50:
                continue
            if r.y0 < ty0 - 5 or r.y0 > extend_bottom + 5:
                continue
            left = min(left, r.x0)
            right = max(right, r.x1)
        return fitz.Rect(
            max(page_rect.x0, left - padding),
            max(page_rect.y0, cap_y0 - padding),
            min(page_rect.x1, right + padding),
            min(page_rect.y1, extend_bottom + padding),
        )

    # --- Strategy 2: horizontal rules as bottom boundary ---------------
    rule_bottom = _find_table_bottom_rule(page, cap_y1, y_ceiling, column)
    # When rules exist, only include content whose y0 is within the ruled
    # area (+ small tolerance for text rows sitting just past the last rule).
    content_y_limit: Optional[float] = None
    if rule_bottom is not None:
        content_y_limit = rule_bottom + 10

    # --- Collect visual elements below caption -------------------------
    vis_rects: list[fitz.Rect] = []

    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if (r.y0 >= cap_y1 - 5
                and (y_ceiling == 0.0 or r.y1 <= y_ceiling + 5)
                and (content_y_limit is None or r.y0 <= content_y_limit)
                and in_col_strict(r) and _is_compact_drawing(r, page_rect)):
            vis_rects.append(r)

    for img_info in page.get_images(full=True):
        for r in page.get_image_rects(img_info[0]):
            r = fitz.Rect(r)
            if (r.y0 >= cap_y1 - 5
                    and (y_ceiling == 0.0 or r.y1 <= y_ceiling + 5)
                    and (content_y_limit is None or r.y0 <= content_y_limit)
                    and in_col_strict(r)):
                vis_rects.append(r)

    for tb in page.get_text("blocks"):
        if tb[6] != 0:
            continue
        bx0, by0, bx1, by1 = tb[:4]
        if by0 < cap_y1 - 2:
            continue
        if y_ceiling > 0.0 and by0 >= y_ceiling - 2:
            continue
        if content_y_limit is not None and by0 > content_y_limit:
            continue
        br = fitz.Rect(bx0, by0, bx1, by1)
        if in_col_strict(br):
            vis_rects.append(br)

    if vis_rects:
        bottom = max(r.y1 for r in vis_rects)
        left = min(min(r.x0 for r in vis_rects), cap_x0)
        right = max(max(r.x1 for r in vis_rects), cap_x1)
    else:
        bottom = min(cap_y1 + 200, page_rect.y1)
        left, right = cap_x0, cap_x1

    if y_ceiling > 0.0:
        bottom = min(bottom, y_ceiling)
    left = max(left, x_lo)
    right = min(right, x_hi)

    return fitz.Rect(
        max(page_rect.x0, left - padding),
        max(page_rect.y0, cap_y0 - padding),
        min(page_rect.x1, right + padding),
        min(page_rect.y1, bottom + padding),
    )


def _table_clip_rect_above(
    page: fitz.Page,
    caption_bbox: Tuple[float, float, float, float],
    padding: float = 5.0,
    y_floor: float = 0.0,
    column: str = "full",
    table_bbox: Optional[Tuple[float, float, float, float]] = None,
    max_distance: float = 300.0,
) -> Optional[fitz.Rect]:
    """Clip rectangle for a table *above* its caption.

    Returns ``None`` when no table content is found above the caption.
    Uses *table_bbox* from ``find_tables()`` when available, otherwise
    looks for horizontal rules and text blocks above the caption.
    *max_distance* limits how far above the caption to search.
    """
    cap_x0, cap_y0, cap_x1, cap_y1 = caption_bbox
    page_rect = page.rect
    x_lo, x_hi = _column_x_bounds(column, page_rect)
    search_floor = max(y_floor, cap_y0 - max_distance)

    def in_col(r: fitz.Rect) -> bool:
        return r.x0 < x_hi and r.x1 > x_lo

    def in_col_strict(r: fitz.Rect) -> bool:
        if column == "full":
            return in_col(r)
        cx = (r.x0 + r.x1) / 2
        return x_lo <= cx <= x_hi

    # --- If find_tables() bbox is provided ---
    if table_bbox is not None:
        tx0, ty0, tx1, ty1 = table_bbox
        top = ty0
        # Extend upward: check for text blocks and drawings just above the
        # find_tables() bbox that are likely column headers missed by the
        # table finder.
        for tb in page.get_text("blocks"):
            if tb[6] != 0:
                continue
            bx0, by0, bx1, by1 = tb[:4]
            if by0 >= search_floor and by1 <= ty0 + 5:
                gap = ty0 - by1
                if gap < 40 and in_col_strict(fitz.Rect(bx0, by0, bx1, by1)):
                    top = min(top, by0)
        for d in page.get_drawings():
            r = fitz.Rect(d["rect"])
            if r.y0 >= search_floor and r.y1 <= ty0 + 5:
                gap = ty0 - r.y1
                if gap < 40 and in_col(r) and _is_compact_drawing(r, page_rect):
                    top = min(top, r.y0)
        # Also extend downward for continuation rows below table_bbox
        extend_bottom = ty1
        changed = True
        while changed:
            changed = False
            for tb in page.get_text("blocks"):
                if tb[6] != 0:
                    continue
                bx0, by0, bx1, by1 = tb[:4]
                block_text = tb[4].strip() if len(tb) > 4 else ""
                if len(block_text) > 200:
                    continue
                if (by0 >= extend_bottom - 2
                        and by0 <= extend_bottom + 8
                        and bx0 >= tx0 - 20
                        and bx1 <= tx1 + 20
                        and by0 < cap_y0 - 2):
                    extend_bottom = max(extend_bottom, by1)
                    changed = True
        top = max(top, y_floor)
        # Don't constrain by column — find_tables() bbox is authoritative.
        left = min(tx0, cap_x0)
        right = max(tx1, cap_x1)
        # Expand horizontal bounds using h-rules in the table Y range.
        for d in page.get_drawings():
            r = fitz.Rect(d["rect"])
            if r.height >= 3 or r.width < 50:
                continue
            if r.y0 < top - 5 or r.y0 > extend_bottom + 5:
                continue
            left = min(left, r.x0)
            right = max(right, r.x1)
        return fitz.Rect(
            max(page_rect.x0, left - padding),
            max(page_rect.y0, top - padding),
            min(page_rect.x1, right + padding),
            min(page_rect.y1, cap_y1 + padding),
        )

    # --- Look for horizontal rules above caption (within max_distance) ---
    col_width = x_hi - x_lo
    rules_above: list[float] = []
    rules_above_rects: list[fitz.Rect] = []
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if r.height >= 3 or r.width < col_width * 0.25:
            continue
        if r.y0 >= cap_y0 or r.y0 < search_floor:
            continue
        # Use centre-based column check.
        rule_cx = (r.x0 + r.x1) / 2
        if rule_cx <= x_lo or rule_cx >= x_hi:
            continue
        rules_above.append(r.y0)
        rules_above_rects.append(r)

    if rules_above:
        table_top = max(min(rules_above), search_floor)
    else:
        # --- Fallback: look for text blocks above caption in same column ---
        text_above: list[fitz.Rect] = []
        for tb in page.get_text("blocks"):
            if tb[6] != 0:
                continue
            bx0, by0, bx1, by1 = tb[:4]
            if by0 >= cap_y0 or by1 < search_floor:
                continue
            br = fitz.Rect(bx0, by0, bx1, by1)
            if in_col_strict(br):
                text_above.append(br)
        if not text_above:
            return None
        # Use gap detection to separate table rows from paragraph text.
        text_above.sort(key=lambda r: r.y0)
        largest_gap = 0.0
        gap_idx = 0
        for i in range(1, len(text_above)):
            gap = text_above[i].y0 - text_above[i - 1].y1
            if gap > largest_gap:
                largest_gap = gap
                gap_idx = i
        if largest_gap > 15:
            # Table starts at the block after the largest gap.
            table_top = max(text_above[gap_idx].y0, search_floor)
        else:
            table_top = max(min(r.y0 for r in text_above), search_floor)

    # Collect content between table_top and caption
    vis_rects: list[fitz.Rect] = []
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if (r.y0 >= table_top - 5 and r.y1 <= cap_y0 + 5
                and in_col(r) and _is_compact_drawing(r, page_rect)):
            vis_rects.append(r)

    for img_info in page.get_images(full=True):
        for r in page.get_image_rects(img_info[0]):
            r = fitz.Rect(r)
            if r.y0 >= table_top - 5 and r.y1 <= cap_y0 + 5 and in_col(r):
                vis_rects.append(r)

    for tb in page.get_text("blocks"):
        if tb[6] != 0:
            continue
        bx0, by0, bx1, by1 = tb[:4]
        if by0 < table_top - 2 or by0 >= cap_y0:
            continue
        br = fitz.Rect(bx0, by0, bx1, by1)
        if in_col_strict(br):
            vis_rects.append(br)

    if vis_rects:
        top = min(r.y0 for r in vis_rects)
        left = min(min(r.x0 for r in vis_rects), cap_x0)
        right = max(max(r.x1 for r in vis_rects), cap_x1)
    else:
        top = table_top
        left, right = cap_x0, cap_x1

    top = max(top, search_floor)

    # Expand horizontal bounds when h-rules extend beyond column.
    if rules_above_rects:
        rule_left = min(r.x0 for r in rules_above_rects)
        rule_right = max(r.x1 for r in rules_above_rects)
        left = min(left, rule_left)
        right = max(right, rule_right)
    # Only constrain to column bounds when content does not extend beyond.
    if left >= x_lo:
        left = max(left, x_lo)
    if right <= x_hi:
        right = min(right, x_hi)

    return fitz.Rect(
        max(page_rect.x0, left - padding),
        max(page_rect.y0, top - padding),
        min(page_rect.x1, right + padding),
        min(page_rect.y1, cap_y1 + padding),
    )


def _page_table_figures(
    page: fitz.Page, image_dir: Optional[Path], doc_id: str, dpi: int = 200,
) -> List[Dict[str, Any]]:
    """Detect tables via captions and render each as a PNG image."""
    captions = _find_table_captions(page)
    if not captions:
        return []

    captions.sort(key=lambda c: c["bbox"][1])

    # Merge table + figure caption positions for boundary detection
    fig_captions = _find_figure_captions(page)
    all_captions = sorted(
        captions + fig_captions, key=lambda c: c["bbox"][1],
    )
    all_cap_tops = [c["bbox"][1] for c in all_captions]

    # Run find_tables() once for the page
    page_tables = _find_page_tables(page)

    tables: List[Dict[str, Any]] = []
    for cap in captions:
        col = _caption_column(cap["bbox"], page.rect.width)
        cap_top = cap["bbox"][1]
        cap_bottom = cap["bbox"][3]

        # y_ceiling / y_floor: only consider captions in the same or
        # overlapping column to avoid cross-column boundaries.
        def _same_col(other_bbox: Tuple[float, ...]) -> bool:
            other_col = _caption_column(other_bbox, page.rect.width)
            if col == "full" or other_col == "full":
                return True
            return col == other_col

        ceiling_candidates = [
            c["bbox"][1] for c in all_captions
            if c["bbox"][1] > cap_top + 5 and _same_col(c["bbox"])
        ]
        y_ceiling = min(ceiling_candidates) if ceiling_candidates else 0.0

        floor_candidates = [
            c["bbox"][3] for c in all_captions
            if c["bbox"][3] < cap_top - 5 and _same_col(c["bbox"])
        ]
        y_floor = max(floor_candidates) if floor_candidates else 0.0

        # Try to match caption with a find_tables() result
        match = _match_caption_to_table(
            page_tables, cap["bbox"], col, page.rect,
            y_ceiling=y_ceiling, y_floor=y_floor,
        )

        if match:
            matched_bbox, direction = match
            if direction == "above":
                clip = _table_clip_rect_above(
                    page, cap["bbox"], y_floor=y_floor, column=col,
                    table_bbox=matched_bbox,
                )
                if clip is None:  # defensive fallback
                    clip = _table_clip_rect(
                        page, cap["bbox"], y_ceiling=y_ceiling, column=col,
                    )
            else:
                clip = _table_clip_rect(
                    page, cap["bbox"], y_ceiling=y_ceiling, column=col,
                    table_bbox=matched_bbox,
                )
        else:
            # No find_tables() match — compare h-rules above and below the
            # caption to decide the table direction.
            x_lo, x_hi = _column_x_bounds(col, page.rect)
            col_width = x_hi - x_lo

            rules_below_n = 0
            rules_above_n = 0
            for d in page.get_drawings():
                r = fitz.Rect(d["rect"])
                if r.height >= 3 or r.width < col_width * 0.25:
                    continue
                rule_cx = (r.x0 + r.x1) / 2
                if rule_cx <= x_lo or rule_cx >= x_hi:
                    continue
                if r.y0 > cap_bottom and (y_ceiling == 0 or r.y0 < y_ceiling):
                    rules_below_n += 1
                elif r.y0 < cap_top and r.y0 > y_floor:
                    rules_above_n += 1

            # Prefer the side with more structured rules.
            if rules_above_n >= 2 and rules_above_n > rules_below_n:
                clip_above = _table_clip_rect_above(
                    page, cap["bbox"], y_floor=y_floor, column=col,
                )
                if clip_above is not None:
                    clip = clip_above
                else:
                    clip = _table_clip_rect(
                        page, cap["bbox"], y_ceiling=y_ceiling, column=col,
                    )
            else:
                # Default: search below caption
                clip = _table_clip_rect(
                    page, cap["bbox"], y_ceiling=y_ceiling, column=col,
                )
                # If no rules below or no text between caption and rules,
                # try above as fallback.
                rule_bottom = _find_table_bottom_rule(
                    page, cap_bottom, y_ceiling, col,
                )
                has_text_below = False
                if rule_bottom is not None:
                    for tb in page.get_text("blocks"):
                        if tb[6] != 0:
                            continue
                        bx0, by0, bx1, by1 = tb[:4]
                        if by0 < cap_bottom - 2 or by0 > rule_bottom + 10:
                            continue
                        bcx = (bx0 + bx1) / 2
                        if col != "full" and not (x_lo <= bcx <= x_hi):
                            continue
                        has_text_below = True
                        break

                if rule_bottom is None or not has_text_below:
                    clip_above = _table_clip_rect_above(
                        page, cap["bbox"], y_floor=y_floor, column=col,
                    )
                    if clip_above is not None:
                        clip = clip_above

        img_bytes = _render_clip(page, clip, dpi=dpi)

        filename = f"{doc_id}_tab{cap['tab_num']}_p{page.number}.png"
        img_path = _save_image(img_bytes, filename, image_dir)

        # Extract table body text from find_tables() within the clip area
        body_text = _extract_table_text_in_clip(page, clip)

        # Fallback: extract raw text from clip when find_tables() gives
        # little or no structured output (common for complex/academic tables).
        if not body_text or len(body_text) < 20:
            raw_text = _extract_clip_raw_text(
                page, clip, exclude_bbox=cap["bbox"],
            )
            if len(raw_text) > len(body_text or ""):
                body_text = raw_text

        tables.append({
            "type": "table",
            "table_caption": cap["caption_text"],
            "table_body": body_text,
            "table_footnote": "",
            "img_path": img_path,
            "page_idx": page.number,
            "metadata": {
                "table_number": cap["tab_num"],
                "width": int(clip.width),
                "height": int(clip.height),
                "ext": "png",
                "dpi": dpi,
            },
        })
    return tables


# ===================================================================
# Figure extraction
# ===================================================================

def _figure_clip_rect(
    page: fitz.Page,
    caption_bbox: Tuple[float, float, float, float],
    padding: float = 5.0,
    y_floor: float = 0.0,
    column: str = "full",
) -> fitz.Rect:
    """Clip rectangle for a figure *above* its caption.

    Priority: embedded images > compact drawing clusters > 200pt fallback.
    *y_floor* prevents bleeding into the previous figure.
    """
    cap_x0, cap_y0, cap_x1, cap_y1 = caption_bbox
    page_rect = page.rect
    x_lo, x_hi = _column_x_bounds(column, page_rect)

    def in_col(r: fitz.Rect) -> bool:
        return r.x0 < x_hi and r.x1 > x_lo

    # 1. Embedded images above the caption
    img_rects: list[fitz.Rect] = []
    for img_info in page.get_images(full=True):
        for r in page.get_image_rects(img_info[0]):
            r = fitz.Rect(r)
            if r.y0 >= y_floor - 5 and r.y1 <= cap_y0 + 10 and in_col(r):
                img_rects.append(r)

    # 2. Compact drawings above the caption
    draw_rects: list[fitz.Rect] = []
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if (r.y0 >= y_floor - 5 and r.y1 <= cap_y0 + 5
                and in_col(r) and _is_compact_drawing(r, page_rect)):
            draw_rects.append(r)

    vis_rects = img_rects or draw_rects

    if vis_rects:
        top = min(r.y0 for r in vis_rects)
        left = min(min(r.x0 for r in vis_rects), cap_x0)
        right = max(max(r.x1 for r in vis_rects), cap_x1)

        # Include short annotations (axis labels, sub-figure titles) above
        annot_floor = max(y_floor, top - 100)
        for tb in page.get_text("blocks"):
            if tb[6] != 0:
                continue
            bx0, by0, bx1, by1 = tb[:4]
            if by0 < annot_floor or by0 >= top:
                continue
            if not in_col(fitz.Rect(bx0, by0, bx1, by1)):
                continue
            if len(tb[4].strip()) > 80:
                continue
            top = min(top, by0)
    else:
        top = max(y_floor, cap_y0 - 200)
        left, right = cap_x0, cap_x1

    top = max(top, y_floor)
    left = max(left, x_lo)
    right = min(right, x_hi)

    return fitz.Rect(
        max(page_rect.x0, left - padding),
        max(page_rect.y0, top - padding),
        min(page_rect.x1, right + padding),
        min(page_rect.y1, cap_y1 + padding),
    )


def _page_figures(
    page: fitz.Page, image_dir: Optional[Path], doc_id: str, dpi: int = 200,
) -> List[Dict[str, Any]]:
    """Detect figures via captions and render each as a PNG image."""
    captions = _find_figure_captions(page)
    if not captions:
        return []

    captions.sort(key=lambda c: c["bbox"][1])
    page_width = page.rect.width

    col_floor: Dict[str, float] = {"L": 0.0, "R": 0.0, "full": 0.0}
    figures: List[Dict[str, Any]] = []

    for cap in captions:
        col = _caption_column(cap["bbox"], page_width)
        if col == "full":
            y_floor = max(col_floor["L"], col_floor["R"], col_floor["full"])
        else:
            y_floor = max(col_floor[col], col_floor["full"])

        clip = _figure_clip_rect(page, cap["bbox"], y_floor=y_floor, column=col)
        img_bytes = _render_clip(page, clip, dpi=dpi)

        filename = f"{doc_id}_fig{cap['fig_num']}_p{page.number}.png"
        img_path = _save_image(img_bytes, filename, image_dir)

        figures.append({
            "type": "image",
            "image_caption": cap["caption_text"],
            "image_footnote": "",
            "text": "",
            "img_path": img_path,
            "page_idx": page.number,
            "metadata": {
                "figure_number": cap["fig_num"],
                "width": int(clip.width),
                "height": int(clip.height),
                "ext": "png",
                "dpi": dpi,
            },
        })

        cap_bottom = cap["bbox"][3]
        if col == "full":
            col_floor["L"] = col_floor["R"] = col_floor["full"] = cap_bottom
        else:
            col_floor[col] = cap_bottom

    return figures


# ===================================================================
# Embedded-image fallback (docs without figure captions)
# ===================================================================

def _page_embedded_images(
    page: fitz.Page,
    doc: fitz.Document,
    image_dir: Optional[Path],
    doc_id: str,
    min_size: int = 150,
) -> List[Dict[str, Any]]:
    """Extract large embedded images directly (no caption detection)."""
    images: List[Dict[str, Any]] = []
    for img_info in page.get_images(full=True):
        try:
            base_image = doc.extract_image(img_info[0])
        except Exception:
            continue
        if not base_image or not base_image.get("image"):
            continue
        width = base_image.get("width", 0)
        height = base_image.get("height", 0)
        if width < min_size or height < min_size:
            continue

        img_bytes = base_image["image"]
        ext = base_image.get("ext", "png")
        img_hash = hashlib.md5(img_bytes).hexdigest()[:10]
        filename = f"{doc_id}_p{page.number}_{img_hash}.{ext}"
        img_path = _save_image(img_bytes, filename, image_dir)

        images.append({
            "type": "image",
            "image_caption": "",
            "image_footnote": "",
            "text": "",
            "img_path": img_path,
            "page_idx": page.number,
            "metadata": {"width": width, "height": height, "ext": ext},
        })
    return images


# ===================================================================
# Public API
# ===================================================================

def parse_pdf(
    pdf_path: str | Path,
    *,
    extract_images: bool = True,
    image_dir: Optional[str | Path] = None,
    doc_id: Optional[str] = None,
    figure_dpi: int = 200,
) -> List[Dict[str, Any]]:
    """Parse a single PDF into a list of content blocks (text, table, image).

    - Documents with table captions  -> tables rendered as images.
    - Documents with figure captions -> figures rendered as images.
    - Otherwise -> text-based tables + embedded-image extraction.
    """
    pdf_path = Path(pdf_path)
    doc_id = doc_id or pdf_path.stem
    img_dir = Path(image_dir) if image_dir else pdf_path.parent / "images"

    content_list: List[Dict[str, Any]] = []
    doc = fitz.open(str(pdf_path))
    try:
        use_fig_captions = (
            _doc_has_captions(doc, _is_figure_caption) if extract_images else False
        )
        use_tab_captions = _doc_has_captions(
            doc, _is_table_caption, line_predicate=_is_table_caption_strict,
        )

        for page in doc:
            content_list.extend(_page_text_blocks(page))

            if use_tab_captions:
                content_list.extend(
                    _page_table_figures(page, img_dir, doc_id, dpi=figure_dpi)
                )
            else:
                # No standard captions — render find_tables() as images
                content_list.extend(
                    _page_table_images_fallback(
                        page, img_dir, doc_id, dpi=figure_dpi,
                    )
                )

            if extract_images:
                if use_fig_captions:
                    content_list.extend(
                        _page_figures(page, img_dir, doc_id, dpi=figure_dpi)
                    )
                # No fallback: skip captionless embedded images — they
                # are typically logos, decorations, or other noise.
    finally:
        doc.close()

    return content_list


def parse_all_pdfs(
    pdf_dir: str | Path,
    *,
    extract_images: bool = True,
    image_dir: Optional[str | Path] = None,
    figure_dpi: int = 200,
    show_progress: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Parse every PDF in a directory. Returns ``{doc_id: content_list}``."""
    pdf_dir = Path(pdf_dir)
    img_dir = Path(image_dir) if image_dir else pdf_dir / "images"
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))

    if show_progress:
        from tqdm.auto import tqdm
        pdf_paths = tqdm(pdf_paths, desc="Parsing PDFs", unit="pdf")

    results: Dict[str, List[Dict[str, Any]]] = {}
    for pdf_path in pdf_paths:
        doc_id = pdf_path.stem
        results[doc_id] = parse_pdf(
            pdf_path,
            extract_images=extract_images,
            image_dir=img_dir,
            doc_id=doc_id,
            figure_dpi=figure_dpi,
        )
        if show_progress:
            pdf_paths.set_postfix(doc=doc_id, blocks=len(results[doc_id]))
    return results
