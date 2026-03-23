from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List

from .constants import SUPPORTED_MODALITIES
from .utils import safe_text, join_non_empty


def normalize_content_item(
    item: Dict[str, Any],
    doc_id: str,
    source_file: str,
) -> Dict[str, Any]:
    """Map one raw parsed item into a unified modality-aware block schema."""
    item_type = safe_text(item.get("type", "generic")).lower() or "generic"
    modality = item_type if item_type in SUPPORTED_MODALITIES else "generic"
    page_idx = item.get("page_idx")

    if modality == "text":
        content = safe_text(item.get("text"))
    elif modality == "table":
        content = join_non_empty(
            [
                f"Caption: {safe_text(item.get('table_caption'))}",
                f"Body: {safe_text(item.get('table_body'))}",
                f"Footnote: {safe_text(item.get('table_footnote'))}",
            ]
        )
    elif modality == "equation":
        content = join_non_empty(
            [
                f"Latex: {safe_text(item.get('latex'))}",
                f"Text: {safe_text(item.get('text'))}",
                f"Caption: {safe_text(item.get('equation_caption'))}",
            ]
        )
    elif modality == "image":
        content = join_non_empty(
            [
                f"Caption: {safe_text(item.get('image_caption') or item.get('img_caption'))}",
                f"Footnote: {safe_text(item.get('image_footnote'))}",
                f"OCR: {safe_text(item.get('text'))}",
            ]
        )
    else:
        content = safe_text(item.get("text") or json.dumps(item, ensure_ascii=False))

    block_id = f"{doc_id}::{modality}::{uuid.uuid4().hex[:10]}"

    return {
        "block_id": block_id,
        "doc_id": doc_id,
        "source_file": source_file,
        "modality": modality,
        "page_idx": page_idx,
        "content": content,
        "metadata": {
            "img_path": item.get("img_path"),
            "table_img_path": item.get("table_img_path"),
            "equation_img_path": item.get("equation_img_path"),
        },
        "raw_item": item,
    }


def normalize_content_list(
    content_list: List[Dict[str, Any]],
    doc_id: str,
    source_file: str,
) -> List[Dict[str, Any]]:
    """Normalize all parser output items for a document."""
    normalized: List[Dict[str, Any]] = []
    for item in content_list:
        if not isinstance(item, dict):
            continue
        block = normalize_content_item(item=item, doc_id=doc_id, source_file=source_file)
        if safe_text(block["content"]):
            normalized.append(block)
    return normalized
