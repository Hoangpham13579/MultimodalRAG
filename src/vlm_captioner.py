"""VLM-based figure & table captioning using OpenAI Vision API.

Sends each image to GPT-5.4-mini (vision) to produce a rich semantic
description, replacing low-quality OCR text.  Descriptions are cached
to a JSON file so re-runs skip already-captioned images.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

# ── Prompt templates ────────────────────────────────────────────────

_IMAGE_SYSTEM_PROMPT = (
    "You are an expert scientific document analyst. "
    "Given an image from a research paper or technical report, "
    "provide a detailed description that captures:\n"
    "1. The type of figure (bar chart, line graph, scatter plot, diagram, photo, etc.)\n"
    "2. All axis labels, legends, and units\n"
    "3. Key data points, trends, and numeric values visible\n"
    "4. Any text or annotations in the image\n"
    "5. The main takeaway or conclusion the figure conveys\n\n"
    "Be precise with numbers. If you can read specific values, include them. "
    "Output a single paragraph of plain text — no markdown formatting."
)

_TABLE_SYSTEM_PROMPT = (
    "You are an expert scientific document analyst. "
    "Given an image of a table from a research paper or technical report, "
    "provide a detailed description that captures:\n"
    "1. The table title/caption if visible\n"
    "2. All column headers and row labels\n"
    "3. Key numeric values and their units\n"
    "4. Any notable patterns, comparisons, or highlighted cells\n"
    "5. The main finding or conclusion the table presents\n\n"
    "Be precise with numbers. Reproduce important values exactly. "
    "Output a single paragraph of plain text — no markdown formatting."
)


def _encode_image_base64(img_path: str) -> Optional[str]:
    """Read an image file and return its base64 encoding."""
    p = Path(img_path)
    if not p.exists() or p.stat().st_size == 0:
        return None
    return base64.b64encode(p.read_bytes()).decode("utf-8")


def _guess_media_type(img_path: str) -> str:
    """Guess MIME type from file extension."""
    ext = Path(img_path).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(ext, "image/png")


class VLMCaptioner:
    """Generate semantic descriptions of figures/tables via OpenAI Vision API.

    Parameters
    ----------
    model       : vision-capable model name (default: gpt-5.4-mini)
    api_key     : OpenAI API key; falls back to OPENAI_API_KEY env var
    base_url    : optional custom endpoint
    max_tokens  : max tokens for the description
    cache_path  : JSON file to cache descriptions (skip re-processing)
    request_delay : seconds to wait between API calls (rate-limit throttle)
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 512,
        cache_path: Optional[str | Path] = None,
        request_delay: float = 1.0,
    ) -> None:
        from openai import OpenAI

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "No OpenAI API key. Set OPENAI_API_KEY env var or pass api_key=."
            )

        kwargs: Dict[str, Any] = {"api_key": resolved_key}
        if base_url:
            kwargs["base_url"] = base_url

        self._client = OpenAI(**kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self._request_delay = request_delay
        self._last_request_time = 0.0

        # Load cache
        self._cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, str] = {}
        if self._cache_path and self._cache_path.exists():
            self._cache = json.loads(self._cache_path.read_text())
            logger.info("VLM cache loaded: %d entries", len(self._cache))

    def _save_cache(self) -> None:
        if self._cache_path:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps(self._cache, ensure_ascii=False, indent=2)
            )

    def describe_image(
        self,
        img_path: str,
        system_prompt: str = _IMAGE_SYSTEM_PROMPT,
        retries: int = 3,
        rate_limit_retries: int = 20,
    ) -> str:
        """Get a VLM description for a single image. Uses cache if available."""
        cache_key = str(Path(img_path).resolve())
        if cache_key in self._cache:
            return self._cache[cache_key]

        b64 = _encode_image_base64(img_path)
        if b64 is None:
            return ""

        media_type = _guess_media_type(img_path)
        attempt = 0
        rl_attempts = 0

        while attempt <= retries:
            # Throttle: wait between requests to respect TPM limits
            elapsed = time.time() - self._last_request_time
            if elapsed < self._request_delay:
                time.sleep(self._request_delay - elapsed)

            try:
                self._last_request_time = time.time()
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{media_type};base64,{b64}",
                                        "detail": "low",
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": "Describe this figure/table in detail.",
                                },
                            ],
                        },
                    ],
                    max_completion_tokens=self.max_tokens,
                )
                description = response.choices[0].message.content.strip()
                self._cache[cache_key] = description
                return description
            except Exception as e:
                err_str = str(e)
                # Rate limit (429): separate retry budget, don't consume normal retries
                if "429" in err_str or "rate_limit" in err_str:
                    rl_attempts += 1
                    if rl_attempts > rate_limit_retries:
                        logger.warning("VLM rate-limit exceeded max retries for %s", img_path)
                        return ""
                    wait = min(2 ** rl_attempts, 60)  # 2s, 4s, 8s…60s
                    logger.info("Rate limited, waiting %ds (rl %d/%d)", wait, rl_attempts, rate_limit_retries)
                    time.sleep(wait)
                    continue  # don't increment attempt
                attempt += 1
                if attempt > retries:
                    logger.warning("VLM failed for %s: %s", img_path, e)
                    return ""
                time.sleep(2 ** attempt)

        return ""

    def caption_blocks(
        self,
        blocks: List[Dict[str, Any]],
        modality: str = "image",
    ) -> List[Dict[str, Any]]:
        """Add VLM descriptions to normalized blocks that have image paths.

        For each block, the VLM description is stored in
        ``block["vlm_description"]`` and the ``content`` field is updated
        to include the VLM description (replacing OCR text for images,
        or augmenting body text for tables).

        Parameters
        ----------
        blocks    : list of normalized blocks (modality == "image" or "table")
        modality  : "image" or "table" — selects the appropriate prompt
        """
        system_prompt = (
            _TABLE_SYSTEM_PROMPT if modality == "table" else _IMAGE_SYSTEM_PROMPT
        )

        captioned = 0
        skipped = 0
        for b in tqdm(blocks, desc=f"VLM captioning ({modality})", leave=False):
            # Find image path from raw_item or metadata
            raw = b.get("raw_item", {})
            img_path = (
                raw.get("img_path")
                or b.get("metadata", {}).get("img_path")
                or b.get("metadata", {}).get("table_img_path")
                or ""
            )

            if not img_path or not Path(img_path).exists():
                skipped += 1
                continue

            description = self.describe_image(img_path, system_prompt=system_prompt)
            if not description:
                skipped += 1
                continue

            b["vlm_description"] = description

            # Rebuild content with VLM description
            if modality == "image":
                caption = raw.get("image_caption") or raw.get("img_caption") or ""
                footnote = raw.get("image_footnote") or ""
                parts = []
                if caption.strip():
                    parts.append(f"Caption: {caption.strip()}")
                if footnote.strip():
                    parts.append(f"Footnote: {footnote.strip()}")
                parts.append(f"VLM Description: {description}")
                b["content"] = "\n".join(parts)
            elif modality == "table":
                # Keep existing caption/body, append VLM description
                b["content"] = b["content"] + f"\nVLM Description: {description}"

            captioned += 1

            # Save cache every 10 successful captions to avoid losing progress
            if captioned % 10 == 0:
                self._save_cache()

        # Final cache save
        self._save_cache()

        logger.info(
            "VLM captioning (%s): %d captioned, %d skipped (no image / API error)",
            modality,
            captioned,
            skipped,
        )
        print(
            f"  VLM captioning ({modality}): {captioned} captioned, "
            f"{skipped} skipped"
        )
        return blocks
