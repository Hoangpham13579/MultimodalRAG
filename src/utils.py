from __future__ import annotations

from typing import Any, List


def safe_text(value: Any) -> str:
    """Normalize optional values to a clean string."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "is_blank"}:
        return ""
    return text


def join_non_empty(parts: List[str], sep: str = "\n") -> str:
    """Join non-empty text parts."""
    return sep.join([p for p in parts if safe_text(p)])
