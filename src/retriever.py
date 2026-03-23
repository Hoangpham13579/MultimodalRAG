"""Hybrid multimodal retriever: dense (ChromaDB + BAAI/bge-m3-base-en-v1.5) + sparse (TF-IDF) + RRF + reranker.

Pipeline
--------
build(modality_records)
  1. Fit sparse TF-IDF index (MultiVectorIndex) over all modalities
  2. Embed each modality with BGEEmbedder
  3. Upsert into a dedicated ChromaDB collection per modality (HNSW, cosine)

retrieve(query, modalities, doc_ids, page_range, top_k)
  1. Metadata pre-filter  → ChromaDB where-clause (doc_ids, page_range)
  2. Dense search         → ChromaDB HNSW top_k_per_stage per modality
  3. Sparse search        → TF-IDF top_k_per_stage, post-hoc metadata filter
  4. RRF fusion           → Reciprocal Rank Fusion (k=60) across both lists
  5. Cross-encoder rerank → BGEReranker on fused top_k_per_stage candidates
  → returns top_k SearchResult objects

This implements the hybrid retrieval pattern from DeepLearning.AI's
"Advanced Retrieval for AI with Chroma" and "Vector Databases with Weaviate"
courses, using RRF as the rank-fusion strategy and a cross-encoder for the
final precision stage.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .embedder import BGEEmbedder, BGEReranker
from .index import MultiVectorIndex
from .types import SearchResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_RRF_K = 60               # RRF constant: higher → gentler rank blending
_CHROMA_PREFIX = "wattbot"  # prefix for all ChromaDB collection names
_NONE_PAGE = -1             # sentinel for NULL page_idx in ChromaDB metadata
_UPSERT_BATCH = 500         # max docs per ChromaDB upsert call

# Lazy-import chromadb so the rest of the package works without it installed
try:
    import chromadb as _chromadb
except ImportError:
    _chromadb = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _record_key(record: Dict[str, Any]) -> str:
    """Return the canonical chunk-level ID for a record.

    Prefers chunk_id (set by process_text_blocks for chunked text) over the
    block_id (original un-chunked block).  This ensures each text chunk gets
    a unique key in the index and lookup table.
    """
    return record.get("chunk_id") or record.get("block_id", "")


def _build_where(
    doc_ids: Optional[List[str]],
    page_range: Optional[Tuple[int, int]],
) -> Optional[Dict[str, Any]]:
    """Build a ChromaDB where-clause from retrieval filter parameters.

    Returns None when no filter is needed (avoids passing an empty where={}).
    All clauses are flattened into a single $and list.

    Examples
    --------
    doc_ids=["dodge2022"]           → {"doc_id": {"$eq": "dodge2022"}}
    page_range=(3, 10)              → {"$and": [page_idx $gte 3, $lte 10]}
    both                            → {"$and": [doc_id ..., page_idx ..., ...]}
    """
    clauses: List[Dict[str, Any]] = []

    if doc_ids:
        if len(doc_ids) == 1:
            clauses.append({"doc_id": {"$eq": doc_ids[0]}})
        else:
            clauses.append({"doc_id": {"$in": doc_ids}})

    if page_range:
        start, end = page_range
        clauses.append({"page_idx": {"$gte": start}})
        clauses.append({"page_idx": {"$lte": end}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _rrf_scores(
    ranked_lists: List[List[str]],
    k: int = _RRF_K,
) -> Dict[str, float]:
    """Compute Reciprocal Rank Fusion scores across multiple ranked lists.

    score(d) = Σ_i  1 / (rank_i(d) + k)

    Documents not present in a list are simply skipped for that list.
    The constant k=60 is the standard value from the original RRF paper
    (Cormack et al., 2009) and is also used in DeepLearning.AI courses.
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + k)
    return scores


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Multimodal hybrid retriever combining dense + sparse search via RRF.

    Parameters
    ----------
    embedder   : BGEEmbedder — wraps BAAI/bge-m3-base-en-v1.5 for dense retrieval
    reranker   : BGEReranker — optional; if None, the reranking stage is skipped
    chroma_dir : path for persistent ChromaDB storage; uses in-memory if None

    Example
    -------
    >>> embedder  = BGEEmbedder()
    >>> reranker  = BGEReranker()
    >>> retriever = HybridRetriever(embedder, reranker, chroma_dir="artifacts/chroma_db")
    >>> retriever.build(modality_records)

    >>> hits = retriever.retrieve(
    ...     "average data center electricity consumption",
    ...     modalities=["text", "table"],
    ...     top_k=5,
    ... )
    """

    def __init__(
        self,
        embedder: BGEEmbedder,
        reranker: Optional[BGEReranker] = None,
        chroma_dir: Optional[str | Path] = None,
    ) -> None:
        if _chromadb is None:
            raise ImportError("pip install chromadb")

        self.embedder = embedder
        self.reranker = reranker

        self._chroma = (
            _chromadb.PersistentClient(path=str(chroma_dir))
            if chroma_dir
            else _chromadb.EphemeralClient()
        )
        self._collections: Dict[str, Any] = {}           # modality → Collection
        self._block_lookup: Dict[str, SearchResult] = {} # chunk_id → SearchResult
        self._sparse = MultiVectorIndex()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(
        self,
        modality_records: Dict[str, List[Dict[str, Any]]],
        show_progress: bool = True,
        force_reindex: bool = False,
    ) -> None:
        """Embed and index all modality records.

        Incremental: if a ChromaDB collection already contains the expected
        number of documents the embedding step is skipped (pass
        force_reindex=True to rebuild from scratch).

        Parameters
        ----------
        modality_records : output of src.process_modalities()
        show_progress    : display tqdm progress bars during embedding
        force_reindex    : delete existing collections and re-embed everything
        """
        logger.info(
            "Fitting sparse TF-IDF index (%d modalities)...", len(modality_records)
        )
        self._sparse.fit(modality_records)

        for modality, records in modality_records.items():
            valid = [r for r in records if (r.get("embedding_text") or "").strip()]
            if not valid:
                logger.info("Skipping empty modality '%s'", modality)
                continue

            coll_name = f"{_CHROMA_PREFIX}_{modality}"

            if force_reindex:
                try:
                    self._chroma.delete_collection(coll_name)
                    logger.info("Deleted existing collection '%s'", coll_name)
                except Exception:
                    pass

            collection = self._chroma.get_or_create_collection(
                name=coll_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._collections[modality] = collection

            existing_count = collection.count()
            if not force_reindex and existing_count == len(valid):
                logger.info(
                    "Collection '%s' up-to-date (%d docs) — skipping embed.",
                    coll_name, existing_count,
                )
                self._populate_lookup(modality, valid)
                continue

            # --- Embed ---
            texts = [r["embedding_text"] for r in valid]
            logger.info(
                "Embedding %d '%s' records with %s...",
                len(texts), modality, self.embedder.model_name,
            )
            embeddings = self.embedder.encode_documents(
                texts, show_progress=show_progress
            )

            ids = [_record_key(r) for r in valid]
            metadatas = [
                {
                    "doc_id":      r.get("doc_id", ""),
                    "block_id":    r.get("block_id", ""),
                    "modality":    r.get("modality", modality),
                    # ChromaDB metadata must be non-null → sentinel -1 for None
                    "page_idx":    (
                        r["page_idx"] if r.get("page_idx") is not None
                        else _NONE_PAGE
                    ),
                    "source_file": r.get("source_file", ""),
                }
                for r in valid
            ]

            # Upsert in batches to stay within ChromaDB payload limits
            for start in range(0, len(ids), _UPSERT_BATCH):
                sl = slice(start, start + _UPSERT_BATCH)
                collection.upsert(
                    ids=ids[sl],
                    embeddings=embeddings[sl].tolist(),
                    documents=texts[sl],
                    metadatas=metadatas[sl],
                )

            logger.info(
                "Indexed %d records → collection '%s'", len(ids), coll_name
            )
            self._populate_lookup(modality, valid)

    def _populate_lookup(
        self, modality: str, records: List[Dict[str, Any]]
    ) -> None:
        """Cache chunk_id → SearchResult proto for fast post-RRF assembly."""
        for r in records:
            key = _record_key(r)
            self._block_lookup[key] = SearchResult(
                block_id=key,
                doc_id=r.get("doc_id", ""),
                modality=r.get("modality", modality),
                score=0.0,
                page_idx=r.get("page_idx"),
                content=r.get("embedding_text", r.get("content", "")),
                metadata=r.get("metadata", {}),
            )

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        modalities: Optional[List[str]] = None,
        doc_ids: Optional[List[str]] = None,
        page_range: Optional[Tuple[int, int]] = None,
        top_k: int = 5,
        top_k_per_stage: int = 20,
        min_score: float = 0.0,
        score_ratio: float = 0.0,
        doc_score_ratio: float = 0.0,
    ) -> List[SearchResult]:
        """Full hybrid retrieval pipeline.

        Parameters
        ----------
        query           : natural-language search query
        modalities      : restrict search to these modalities; None = all indexed
        doc_ids         : restrict to these document IDs; None = all documents
        page_range      : (start, end) inclusive page filter; None = all pages
        top_k           : final number of results to return
        top_k_per_stage : candidate pool size per retriever before fusion/rerank
        min_score       : drop hits with reranker/RRF score below this threshold
        score_ratio     : drop hits scoring less than this fraction of the top
                          hit's score (e.g. 0.25 keeps only hits ≥ 25% of top)
        doc_score_ratio : document-level filter — for each doc_id, compute its
                          best chunk score; drop all chunks from documents whose
                          best score is less than this fraction of the overall
                          best document score (e.g. 0.5 keeps docs ≥ 50% of top)

        Returns
        -------
        List[SearchResult]
            Sorted by final score (cross-encoder if reranker is set, else RRF).

        Notes
        -----
        - Dense + sparse candidates feed into RRF → fused top_k_per_stage.
        - If BGEReranker is attached, the fused pool is then reranked.
        - Metadata filtering for dense uses ChromaDB where-clauses (pre-filter);
          for sparse it is applied post-hoc since MultiVectorIndex has no
          native metadata filter.
        - Score filtering (min_score, score_ratio) is applied AFTER reranking
          so the cross-encoder's calibrated scores drive the cutoff.
        """
        if not query.strip():
            return []

        target = modalities or list(self._collections.keys())
        where = _build_where(doc_ids, page_range)

        # 1. Dense retrieval (per-modality ChromaDB HNSW)
        dense_ranked = self._dense_search(query, target, where, top_k_per_stage)

        # 2. Sparse retrieval (TF-IDF, post-hoc metadata filter)
        sparse_ranked = self._sparse_search(
            query, target, doc_ids, page_range, top_k_per_stage
        )

        # 3. RRF fusion
        rrf = _rrf_scores([dense_ranked, sparse_ranked])
        fused = sorted(rrf.items(), key=lambda x: x[1], reverse=True)

        # 4. Assemble SearchResult objects from lookup
        candidates: List[SearchResult] = []
        for chunk_id, rrf_score in fused[:top_k_per_stage]:
            proto = self._block_lookup.get(chunk_id)
            if proto is None:
                continue
            candidates.append(
                SearchResult(
                    block_id=proto.block_id,
                    doc_id=proto.doc_id,
                    modality=proto.modality,
                    score=rrf_score,
                    page_idx=proto.page_idx,
                    content=proto.content,
                    metadata=proto.metadata,
                )
            )

        if not candidates:
            return []

        # 5. Cross-encoder reranking
        if self.reranker:
            final = self.reranker.rerank(query, candidates, top_k=top_k)
        else:
            final = candidates[:top_k]

        # 6. Score-based filtering — prune low-confidence hits
        if final and (min_score > 0 or score_ratio > 0):
            top_score = final[0].score
            final = [
                h for h in final
                if h.score >= min_score
                and (score_ratio <= 0 or top_score <= 0 or h.score / top_score >= score_ratio)
            ]

        # 7. Document-level pruning — drop entire documents whose best
        #    chunk score is too low relative to the best document's score.
        #    This prevents weakly-related documents from inflating ref_ids.
        if final and doc_score_ratio > 0:
            doc_best: Dict[str, float] = {}
            for h in final:
                if h.doc_id not in doc_best or h.score > doc_best[h.doc_id]:
                    doc_best[h.doc_id] = h.score
            best_doc_score = max(doc_best.values())
            if best_doc_score > 0:
                keep_docs = {
                    did for did, s in doc_best.items()
                    if s / best_doc_score >= doc_score_ratio
                }
                final = [h for h in final if h.doc_id in keep_docs]

        return final

    # ------------------------------------------------------------------
    # Internal search helpers
    # ------------------------------------------------------------------

    def _dense_search(
        self,
        query: str,
        modalities: List[str],
        where: Optional[Dict[str, Any]],
        top_k: int,
    ) -> List[str]:
        """Run HNSW cosine search across ChromaDB collections.

        Queries each modality collection independently, merges results into a
        single global ranking by similarity score, and returns the top_k
        chunk_ids in descending similarity order.
        """
        query_emb = self.embedder.encode_query(query).tolist()
        all_hits: List[Tuple[float, str]] = []  # (similarity, chunk_id)

        for modality in modalities:
            collection = self._collections.get(modality)
            if not collection:
                continue
            count = collection.count()
            if count == 0:
                continue

            n_results = min(top_k, count)
            kwargs: Dict[str, Any] = {
                "query_embeddings": [query_emb],
                "n_results": n_results,
                "include": ["distances"],
            }
            if where:
                kwargs["where"] = where

            try:
                res = collection.query(**kwargs)
            except Exception as exc:
                logger.warning(
                    "ChromaDB query error (modality=%s): %s", modality, exc
                )
                continue

            ids: List[str] = res["ids"][0]
            # ChromaDB cosine space stores distance = 1 - cosine_similarity
            dists: List[float] = res["distances"][0]
            for chunk_id, dist in zip(ids, dists):
                all_hits.append((1.0 - float(dist), chunk_id))

        # Global ranking across all modalities by similarity (descending)
        all_hits.sort(key=lambda x: x[0], reverse=True)
        return [cid for _, cid in all_hits[:top_k]]

    def _sparse_search(
        self,
        query: str,
        modalities: List[str],
        doc_ids: Optional[List[str]],
        page_range: Optional[Tuple[int, int]],
        top_k: int,
    ) -> List[str]:
        """Run TF-IDF sparse search with post-hoc metadata filtering.

        MultiVectorIndex has no native where-clause, so filters are applied
        after retrieval.  Returns chunk_ids in TF-IDF rank order.
        """
        results = self._sparse.search(query, modalities=modalities, top_k=top_k)

        if doc_ids:
            doc_set = set(doc_ids)
            results = [r for r in results if r.doc_id in doc_set]

        if page_range:
            start, end = page_range
            results = [
                r for r in results
                if r.page_idx is not None and start <= r.page_idx <= end
            ]

        return [r.block_id for r in results]
