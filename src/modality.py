from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from .embedder import BGEEmbedder

logger = logging.getLogger(__name__)


def split_by_modality(blocks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group normalized blocks by modality."""
    grouped: Dict[str, List[Dict[str, Any]]] = {
        "text": [],
        "table": [],
        "equation": [],
        "image": [],
        "generic": [],
    }
    for b in blocks:
        modality = b.get("modality", "generic")
        if modality not in grouped:
            modality = "generic"
        grouped[modality].append(b)
    return grouped


# ---------------------------------------------------------------------------
# Semantic chunking
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using punctuation boundaries."""
    raw = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in raw if s.strip()]


def semantic_chunk_text(
    text: str,
    embedder: "BGEEmbedder",
    max_chunk_size: int = 300,
    min_chunk_size: int = 60,
    similarity_threshold: float = 0.5,
) -> List[str]:
    """Split *text* into semantically coherent chunks.

    Algorithm
    ---------
    1. Segment the text into sentences.
    2. Embed every sentence with the same bge-m3 model used for retrieval
       (no extra VRAM — reuses the already-loaded model).
    3. Compute cosine similarity between consecutive sentence embeddings.
    4. Insert a chunk boundary wherever the similarity drops below
       *similarity_threshold* **and** the current chunk already has at
       least *min_chunk_size* words.  Also force a break when a chunk
       would exceed *max_chunk_size* words.

    Parameters
    ----------
    text                : the full text of one normalised block
    embedder            : a loaded :class:`BGEEmbedder` instance
    max_chunk_size      : hard upper-bound on chunk length (words)
    min_chunk_size      : minimum words before a semantic break is allowed
    similarity_threshold: cosine-similarity cutoff for inserting a break
    """
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [text]

    # Embed all sentences in one batch (fast — short sequences)
    embeddings = embedder.encode_documents(sentences, show_progress=False)

    # Cosine similarity between consecutive sentences (already L2-normed)
    similarities = [
        float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ]

    chunks: List[str] = []
    current_chunk: List[str] = [sentences[0]]
    current_word_count = len(sentences[0].split())

    for i, sim in enumerate(similarities):
        next_sentence = sentences[i + 1]
        next_words = len(next_sentence.split())

        should_break = (
            (sim < similarity_threshold and current_word_count >= min_chunk_size)
            or (current_word_count + next_words > max_chunk_size)
        )

        if should_break:
            chunks.append(" ".join(current_chunk))
            current_chunk = [next_sentence]
            current_word_count = next_words
        else:
            current_chunk.append(next_sentence)
            current_word_count += next_words

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ---------------------------------------------------------------------------
# Modality processors
# ---------------------------------------------------------------------------

def process_text_blocks(
    text_blocks: List[Dict[str, Any]],
    embedder: "BGEEmbedder",
    max_chunk_size: int = 300,
    min_chunk_size: int = 60,
    similarity_threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """Semantic-chunk text blocks and produce index-ready records."""
    processed: List[Dict[str, Any]] = []
    for b in tqdm(text_blocks, desc="Chunking text blocks", leave=False):
        chunks = semantic_chunk_text(
            b["content"],
            embedder,
            max_chunk_size=max_chunk_size,
            min_chunk_size=min_chunk_size,
            similarity_threshold=similarity_threshold,
        )
        for idx, c in enumerate(chunks):
            item = dict(b)
            item["embedding_text"] = c
            item["chunk_id"] = f"{b['block_id']}::c{idx}"
            processed.append(item)
    return processed


def process_single_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Wrap non-text blocks (table, equation, image) as single-chunk records."""
    processed: List[Dict[str, Any]] = []
    for b in blocks:
        item = dict(b)
        item["embedding_text"] = b["content"]
        item["chunk_id"] = f"{b['block_id']}::c0"
        processed.append(item)
    return processed


# Backwards-compatible aliases
process_table_blocks = process_single_blocks
process_equation_blocks = process_single_blocks
process_image_blocks = process_single_blocks


def process_modalities(
    grouped_blocks: Dict[str, List[Dict[str, Any]]],
    embedder: "BGEEmbedder",
    max_chunk_size: int = 300,
    min_chunk_size: int = 60,
    similarity_threshold: float = 0.5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Apply modality-specific processing and return index-ready records.

    Text and generic blocks are split using semantic chunking (requires
    a loaded ``BGEEmbedder``).  Tables, equations, and images are kept
    as single records.
    """
    chunk_kw = dict(
        embedder=embedder,
        max_chunk_size=max_chunk_size,
        min_chunk_size=min_chunk_size,
        similarity_threshold=similarity_threshold,
    )
    steps = [
        ("text",     lambda: process_text_blocks(grouped_blocks.get("text", []), **chunk_kw)),
        ("table",    lambda: process_single_blocks(grouped_blocks.get("table", []))),
        ("equation", lambda: process_single_blocks(grouped_blocks.get("equation", []))),
        ("image",    lambda: process_single_blocks(grouped_blocks.get("image", []))),
        ("generic",  lambda: process_text_blocks(grouped_blocks.get("generic", []), **chunk_kw)),
    ]
    result = {}
    for name, fn in tqdm(steps, desc="Processing modalities"):
        result[name] = fn()
    return result
