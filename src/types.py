from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class SearchResult:
    """Single retrieval hit returned by the multi-vector index."""

    block_id: str
    doc_id: str
    modality: str
    score: float
    page_idx: Optional[int]
    content: str
    metadata: Dict[str, Any]
