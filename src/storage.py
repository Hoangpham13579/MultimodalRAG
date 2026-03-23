from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def flatten_records(modality_records: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Flatten modality buckets into a single list for persistence/export."""
    all_records: List[Dict[str, Any]] = []
    for records in modality_records.values():
        all_records.extend(records)
    return all_records


def build_vectordb_payloads(modality_records: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    """Prepare per-modality payload lists for vector DB upsert operations."""
    payloads: Dict[str, List[Dict[str, Any]]] = {}

    for modality, records in modality_records.items():
        points: List[Dict[str, Any]] = []
        for rec in records:
            points.append(
                {
                    "id": rec.get("chunk_id", rec.get("block_id")),
                    "text": rec.get("embedding_text", rec.get("content", "")),
                    "payload": {
                        "doc_id": rec.get("doc_id"),
                        "block_id": rec.get("block_id"),
                        "chunk_id": rec.get("chunk_id"),
                        "modality": rec.get("modality"),
                        "page_idx": rec.get("page_idx"),
                        "source_file": rec.get("source_file"),
                        "metadata": rec.get("metadata", {}),
                    },
                }
            )
        payloads[modality] = points

    return payloads


def save_parsed_artifacts(
    output_dir: str | Path,
    normalized_blocks: List[Dict[str, Any]],
    modality_records: Dict[str, List[Dict[str, Any]]],
    vectordb_payloads: Dict[str, List[Dict[str, Any]]],
) -> None:
    """Persist parsing/indexing artifacts to JSON files for reproducibility."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "normalized_blocks.json").open("w", encoding="utf-8") as f:
        json.dump(normalized_blocks, f, ensure_ascii=False, indent=2)

    with (out / "modality_records.json").open("w", encoding="utf-8") as f:
        json.dump(modality_records, f, ensure_ascii=False, indent=2)

    with (out / "vectordb_payloads.json").open("w", encoding="utf-8") as f:
        json.dump(vectordb_payloads, f, ensure_ascii=False, indent=2)
