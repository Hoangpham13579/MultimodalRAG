"""Dense embedding and cross-encoder reranking using the BAAI/bge-m3-base-en-v1.5 family.

Model choices
-------------
- Embedding:  BAAI/bge-m3-base-en-v1.5
  Consistently top-ranked on MTEB retrieval, multilingual, handles long
  scientific passages without truncation.

- Reranker:   BAAI/bge-reranker-v2-m3 (568M params, cross-encoder)
  Companion to bge-m3-base-en-v1.5; jointly encodes (query, passage) pairs for precise
  relevance scoring in a retrieve-then-rerank pipeline.

Notes
-----
- bge-m3-base-en-v1.5 requires no query/document instruction prefix (unlike bge-v1.5).
- Both models benefit from GPU; CUDA is auto-detected.
- Embeddings are L2-normalised → cosine similarity == dot product.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from .types import SearchResult

logger = logging.getLogger(__name__)

_EMBED_MODEL = "BAAI/bge-m3-base-en-v1.5"
_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _auto_device() -> str:
    """Return 'cuda' if a GPU is available, otherwise 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ---------------------------------------------------------------------------
# Dense encoder
# ---------------------------------------------------------------------------

class BGEEmbedder:
    """Dense encoder using BAAI/bge-m3 via sentence-transformers.

    Key properties
    --------------
    - 8192-token context window  → handles long table/text blocks intact
    - Multilingual               → covers cross-lingual scientific citations
    - No prefix required         → simpler than bge-v1.5 instruction family
    - L2-normalised output       → cosine similarity == dot product

    Parameters
    ----------
    model_name   : HuggingFace model ID (default: BAAI/bge-m3)
    device       : 'cuda' | 'cpu' | None (auto-detect)
    batch_size   : encoding batch size; reduce if OOM on GPU

    Usage
    -----
    >>> embedder   = BGEEmbedder()
    >>> doc_embs   = embedder.encode_documents(["Energy use in data centers..."])
    >>> query_emb  = embedder.encode_query("data center electricity consumption")
    """

    def __init__(
        self,
        model_name: str = _EMBED_MODEL,
        device: Optional[str] = None,
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("pip install sentence-transformers>=3.0") from exc

        self.model_name = model_name
        self.batch_size = batch_size
        self._device = device or _auto_device()
        self._st = SentenceTransformer(model_name, device=self._device)
        logger.info(
            "BGEEmbedder loaded: %s on %s (dim=%d)",
            model_name, self._device, self.dim,
        )

    @property
    def dim(self) -> int:
        """Output embedding dimensionality (1024 for bge-m3)."""
        return self._st.get_sentence_embedding_dimension()  # type: ignore[return-value]

    def encode_documents(
        self,
        texts: List[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode a list of document passages.

        Returns
        -------
        np.ndarray
            Float32 array of shape (N, dim), L2-normalised.
        """
        return self._st.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )  # type: ignore[return-value]

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single search query.

        Returns
        -------
        np.ndarray
            Float32 array of shape (dim,), L2-normalised.
        """
        return self._st.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]  # type: ignore[index]


# ---------------------------------------------------------------------------
# Cross-encoder reranker
# ---------------------------------------------------------------------------

class BGEReranker:
    """Cross-encoder reranker using BAAI/bge-reranker-v2-m3.

    Designed for retrieve-then-rerank: obtain a broad candidate set from the
    first-stage retriever (e.g. top-20 via RRF), then rerank with this
    cross-encoder for maximum precision.  The model jointly reads the full
    (query, passage) pair, producing finer-grained scores than bi-encoders.

    Parameters
    ----------
    model_name   : HuggingFace model ID (default: BAAI/bge-reranker-v2-m3)
    device       : 'cuda' | 'cpu' | None (auto-detect)

    Usage
    -----
    >>> reranker  = BGEReranker()
    >>> reranked  = reranker.rerank(query, candidates, top_k=5)
    """

    def __init__(
        self,
        model_name: str = _RERANK_MODEL,
        device: Optional[str] = None,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("pip install sentence-transformers>=3.0") from exc

        self.model_name = model_name
        self._device = device or _auto_device()
        self._ce = CrossEncoder(model_name, device=self._device)
        logger.info("BGEReranker loaded: %s on %s", model_name, self._device)

    def rerank(
        self,
        query: str,
        candidates: List[SearchResult],
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Score every (query, candidate) pair; return top_k by cross-encoder score.

        Parameters
        ----------
        query      : natural-language user query
        candidates : SearchResult list from first-stage retrieval
        top_k      : number of results to return

        Returns
        -------
        List[SearchResult] sorted by cross-encoder score (descending).
        """
        if not candidates:
            return []

        pairs = [(query, c.content) for c in candidates]
        raw = self._ce.predict(pairs, show_progress_bar=False)
        scores: List[float] = raw.tolist() if hasattr(raw, "tolist") else list(raw)

        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [
            SearchResult(
                block_id=r.block_id,
                doc_id=r.doc_id,
                modality=r.modality,
                score=float(s),
                page_idx=r.page_idx,
                content=r.content,
                metadata=r.metadata,
            )
            for s, r in ranked[:top_k]
        ]
