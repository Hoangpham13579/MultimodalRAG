from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Optional

from .constants import TOKEN_RE
from .types import SearchResult
from .utils import safe_text


class MultiVectorIndex:
    """Modality-aware pure-Python TF-IDF multi-vector index for retrieval prototyping."""

    def __init__(self) -> None:
        self._stores: Dict[str, Dict[str, Any]] = {}

    def fit(self, modality_records: Dict[str, List[Dict[str, Any]]]) -> None:
        """Build one TF-IDF store per modality collection."""
        self._stores = {}

        for modality, records in modality_records.items():
            texts = [r.get("embedding_text", "") for r in records if safe_text(r.get("embedding_text"))]
            filtered_records = [r for r in records if safe_text(r.get("embedding_text"))]
            if not texts:
                continue

            tokenized = [self._tokenize(t) for t in texts]
            doc_freq = Counter()
            for tokens in tokenized:
                for tok in set(tokens):
                    doc_freq[tok] += 1

            n_docs = max(1, len(tokenized))
            idf = {tok: math.log((n_docs + 1) / (df + 1)) + 1.0 for tok, df in doc_freq.items()}

            doc_vectors = [self._build_tfidf_vector(tokens, idf) for tokens in tokenized]
            self._stores[modality] = {
                "idf": idf,
                "doc_vectors": doc_vectors,
                "records": filtered_records,
            }

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize text for sparse TF-IDF vectorization."""
        return TOKEN_RE.findall(text.lower())

    @staticmethod
    def _build_tfidf_vector(tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
        """Build an L2-normalized sparse TF-IDF vector."""
        if not tokens:
            return {}
        tf = Counter(tokens)
        vec: Dict[str, float] = {}
        for tok, count in tf.items():
            vec[tok] = float(count) * float(idf.get(tok, 0.0))

        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            for tok in list(vec.keys()):
                vec[tok] /= norm
        return vec

    @staticmethod
    def _cosine_sparse(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
        """Compute cosine similarity between two sparse normalized vectors."""
        if not vec_a or not vec_b:
            return 0.0
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        return sum(val * vec_b.get(tok, 0.0) for tok, val in vec_a.items())

    def search(
        self,
        query: str,
        modalities: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Search selected modalities independently and return top global hits."""
        candidates: List[SearchResult] = []
        target_modalities = modalities or list(self._stores.keys())

        for modality in target_modalities:
            store = self._stores.get(modality)
            if not store:
                continue

            idf = store["idf"]
            doc_vectors = store["doc_vectors"]
            records = store["records"]

            q_tokens = self._tokenize(query)
            q_vec = self._build_tfidf_vector(q_tokens, idf)
            if not q_vec:
                continue

            scored = [(self._cosine_sparse(q_vec, d_vec), i) for i, d_vec in enumerate(doc_vectors)]
            scored = [x for x in scored if x[0] > 0]
            scored.sort(key=lambda x: x[0], reverse=True)

            ranked_idx = scored[:top_k]
            for sim, idx in ranked_idx:
                rec = records[idx]
                candidates.append(
                    SearchResult(
                        block_id=rec.get("chunk_id", rec.get("block_id", "")),
                        doc_id=rec.get("doc_id", ""),
                        modality=rec.get("modality", modality),
                        score=float(sim),
                        page_idx=rec.get("page_idx"),
                        content=rec.get("embedding_text", rec.get("content", "")),
                        metadata=rec.get("metadata", {}),
                    )
                )

        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]

    def search_hybrid(
        self,
        query: str,
        top_k_per_modality: int = 3,
        top_k: int = 8,
        modality_weights: Optional[Dict[str, float]] = None,
    ) -> List[SearchResult]:
        """Search all modalities and fuse ranked lists with modality weights."""
        weights = modality_weights or {}
        fused: Dict[str, SearchResult] = {}

        for modality in self._stores.keys():
            hits = self.search(query, modalities=[modality], top_k=top_k_per_modality)
            w = float(weights.get(modality, 1.0))
            for h in hits:
                h.score *= w
                existing = fused.get(h.block_id)
                if (existing is None) or (h.score > existing.score):
                    fused[h.block_id] = h

        final_hits = sorted(fused.values(), key=lambda x: x.score, reverse=True)
        return final_hits[:top_k]
