# Multimodal RAG (PDF parsing, VLM captioning, semantic chunking, keyword matching, RRF fusion, Cross-Encoder Reranker, LLM Generation)

A multimodal Retrieval-Augmented Generation (RAG) system for energy research QA. It parses scientific PDFs into text, table, and figure blocks using PyMuPDF, enriches visual blocks with GPT-5.4-mini vision captions, applies semantic chunking (BGE-base-en-v1.5 cosine similarity) for text and single-chunk wrapping for non-text modalities, then indexes all chunks into a dual-retrieval system — dense (ChromaDB HNSW, 768-dim embeddings) and sparse (TF-IDF). At query time, both retrieval paths are fused via Reciprocal Rank Fusion (k=60), reranked by a cross-encoder (BGE-reranker-v2-m3), score-filtered, and fed to GPT-5.4-mini for structured answer generation. The architecture is inspired by the [Retrieval Augmented Generation (RAG) course](https://www.coursera.org/learn/retrieval-augmented-generation-rag?msockid=1a8a638caa766dd837b677e4abda6c53) provided by DeepLearning.AI on Coursera.

Built for the [WattBot2025 Kaggle competition](https://www.kaggle.com/competitions/WattBot2025/overview), which provides a corpus of energy-domain scientific PDFs along with labeled QA pairs (`train_QA.csv`) for evaluation and unlabeled questions (`test_Q.csv`) for inference. The task is to extract precise answers — including values, units, and source references — from the provided documents.

## Quick Start

### 1. Install dependencies

Create conda env with python 3.11

```bash
pip install -r requirements.txt
```

### 2. Set up your OpenAI API key

Create a `.env` file in the project root:

```bash
touch .env
```

Then open `.env` and add the placeholder with your actual key:

```
OPENAI_API_KEY=sk-your-api-key-here
```

> **Note:** Never commit your `.env` file. The API key is used by both VLM captioning and LLM generation steps.

### 3. Run the pipeline

Open `rag_pipeline.ipynb` and run all cells top-to-bottom. The notebook handles the full pipeline: data loading → PDF parsing → normalization → VLM captioning → semantic chunking → index building → retrieval → generation → evaluation.

---

## End-to-End Architecture

![RAG System Architecture](assets/RAG_System.jpg)

## Pipeline Walkthrough (Input → Output)

### Offline Indexing

#### 1. PDF Parsing (`src/pdf_parser.py`)

Raw PDFs are processed by **PyMuPDF** into structured content blocks. The parser detects three block types:

- **Text** — full-page text with reading-order reconstruction and column-aware layout handling
- **Table** — detected via `"Table N:"` caption regex + `find_tables()` and horizontal-rule boundary heuristics, rendered as PNG at 200 DPI
- **Figure** — detected via `"Figure N:"` caption regex, embedded images extracted from the same column region, rendered as PNG at 200 DPI

After parsing, blocks are normalized (`src/normalize.py`) into a unified schema with a unique `block_id`, `modality` tag, `content` string, and `metadata`.

**Extracted examples:**

| Extracted Figure | Extracted Table |
|:---:|:---:|
| ![Extracted Figure](assets/chen2024_fig5_p6.png) | ![Extracted Table](assets/chung2025_tab3_p22.png) |



#### 2. VLM Captioning — Table / Figure only (`src/vlm_captioner.py`)

Only **Table** and **Figure** blocks are sent to a **Vision Language Model** (GPT-5.4-mini vision) which describes the visual content. Text blocks bypass this step entirely.

- **Images:** OCR text is *replaced* with a rich VLM description (e.g., `"Describe chart showing..."`)
- **Tables:** VLM description is *appended* to the existing caption + body text

The output is **caption text blocks** — enriched content that captures visual information as text. Results are cached to `artifacts/vlm_caption_cache.json`.

#### 3. Chunking (`src/modality.py`)

All blocks (text + VLM-captioned table/figure) are then chunked via two strategies:

| Path | Applies to | Strategy |
|---|---|---|
| **Semantic Chunking** | Text / Generic blocks | Sentences are embedded with BGE-base-en-v1.5, consecutive cosine similarities are computed, and chunk boundaries are inserted where similarity drops below a threshold (respecting min/max chunk size) |
| **Single Chunking** | Table / Image / Equation blocks | Entire block = one chunk (no splitting) |

Both paths produce chunks with a unique `chunk_id` and an `embedding_text` field.

#### 4. Dual Indexing (`src/embedder.py` + `src/index.py`)

Each chunk is indexed into **two parallel systems**:

| Path | Process | Output |
|---|---|---|
| **Semantic Embed** (BAAI/bge-base-en-v1.5) | Chunk text → 768-dim dense vector (L2-normalized) | **Dense Index** — ChromaDB HNSW ANN search, per-modality collections |
| **Keyword Extract** (TF-IDF) | Chunk text → token frequencies weighted by IDF, L2-normalized sparse vector | **Sparse Index** — TF-IDF store, per-modality stores |

Artifacts are persisted to `artifacts/` (ChromaDB SQLite + JSON files).

---

### Online Retrieval (`src/retriever.py` → `HybridRetriever`)

At query time, the **User Query** is sent through a multi-stage retrieval pipeline:

1. **Dense Search** — Query is embedded with BGE-base-en-v1.5 and searched against ChromaDB HNSW collections. Produces a **dense ranked list** sorted by cosine similarity.
2. **Sparse Search** — Query is tokenized and scored against the TF-IDF index. Produces a **sparse ranked list**.
3. **Reciprocal Rank Fusion (RRF), k=60** — Combines both ranked lists into **fused candidates**: $\text{score}(d) = \sum_{\text{list}} \frac{1}{\text{rank}(d) + 60}$. Balances semantic and lexical relevance without tuning weights.
4. **Cross-Encoder Reranker** (BAAI/bge-reranker-v2-m3) — Fused candidates are re-scored by jointly encoding (query, passage) pairs. Produces **reranked top-k hits**.
5. **Score Filter** (`min_score`, `score_ratio`) — Prunes low-quality hits:
   - `min_score`: absolute score cutoff
   - `score_ratio`: relative to top hit (`hit_score / top_score ≥ ratio`)
   - `doc_score_ratio`: drops entire documents whose best hit scores too low

**Output: filtered hits** — `List[SearchResult]` sorted by final score.

---
## Key Models

| Role | Model | Parameters | Dimensions |
|---|---|---|---|
| **Embedding** | BAAI/bge-base-en-v1.5 | 109M | 768-dim, 512-token context |
| **Reranking** | BAAI/bge-reranker-v2-m3 | 568M | Cross-encoder |
| **VLM Captioning** | GPT-5.4-mini (vision) | — | OpenAI API |
| **Generation** | GPT-5.4-mini | — | OpenAI API |