"""LLM-based answer generation for the WattBot RAG pipeline.

Takes a question + retrieved context hits and produces structured answers
matching the train_QA.csv schema: answer, answer_value, answer_unit,
ref_id, ref_url, supporting_materials, explanation.

Uses OpenAI-compatible chat completion API (works with OpenAI, Azure,
or any OpenAI-compatible endpoint).
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .types import SearchResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RAGAnswer:
    """Structured answer produced by the generator."""

    question_id: str
    question: str
    answer: str
    answer_value: str
    answer_unit: str
    ref_id: str          # e.g. "['patterson2021']"
    ref_url: str         # e.g. "['https://...']"
    supporting_materials: str
    explanation: str
    retrieved_hits: List[SearchResult] = field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.question_id,
            "question": self.question,
            "answer": self.answer,
            "answer_value": self.answer_value,
            "answer_unit": self.answer_unit,
            "ref_id": self.ref_id,
            "ref_url": self.ref_url,
            "supporting_materials": self.supporting_materials,
            "explanation": self.explanation,
        }


# ---------------------------------------------------------------------------
# Metadata lookup
# ---------------------------------------------------------------------------

def build_doc_lookup(
    metadata_df,
) -> Dict[str, Dict[str, str]]:
    """Build doc_id → {ref_id, url, title, year, type} from metadata.csv DataFrame."""
    lookup = {}
    for _, row in metadata_df.iterrows():
        doc_id = str(row.get("id", "")).strip()
        if not doc_id:
            continue
        lookup[doc_id] = {
            "ref_id": doc_id,
            "url": str(row.get("url", "")).strip(),
            "title": str(row.get("title", "")).strip(),
            "year": str(row.get("year", "")).strip(),
            "type": str(row.get("type", "")).strip(),
        }
    return lookup


def resolve_refs(
    hits: List[SearchResult],
    doc_lookup: Dict[str, Dict[str, str]],
    ref_score_ratio: float = 0.0,
) -> Tuple[str, str]:
    """Extract unique ref_ids and ref_urls from retrieval hits.

    Parameters
    ----------
    hits            : scored retrieval results
    doc_lookup      : from build_doc_lookup()
    ref_score_ratio : only include documents whose best hit score is at
                      least this fraction of the overall best score.
                      0.0 disables (include all hit docs).

    Returns formatted strings like "['id1','id2']" and "['url1','url2']".
    """
    # Aggregate best score per document
    doc_best: Dict[str, float] = {}
    for h in hits:
        did = h.doc_id
        if did in doc_lookup:
            if did not in doc_best or h.score > doc_best[did]:
                doc_best[did] = h.score
    if not doc_best:
        return "is_blank", "is_blank"

    # Apply score ratio filter at document level
    if ref_score_ratio > 0:
        best = max(doc_best.values())
        if best > 0:
            doc_best = {d: s for d, s in doc_best.items() if s / best >= ref_score_ratio}

    if not doc_best:
        return "is_blank", "is_blank"

    # Sort by score descending for deterministic order
    sorted_docs = sorted(doc_best.keys(), key=lambda d: doc_best[d], reverse=True)
    ref_ids = [f"'{doc_lookup[d]['ref_id']}'" for d in sorted_docs]
    ref_urls = [f"'{doc_lookup[d]['url']}'" for d in sorted_docs]
    return f"[{','.join(ref_ids)}]", f"[{','.join(ref_urls)}]"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are WattBot, an expert QA system for energy, sustainability, and AI/ML \
environmental-impact research. You answer questions using ONLY the provided \
context passages. Each passage has a [DOC_ID], modality tag, and page number.

RULES:
1. If relevant information exists in the context, ALWAYS provide your best \
answer — even if you are not 100% certain. Partial or approximate answers \
are far better than refusing to answer.
2. If the answer requires simple arithmetic from context values, compute it.
3. Only answer "Unable to answer with confidence based on the provided \
documents." when the context contains absolutely NO relevant information. \
If there is ANY related content, use it to form a best-effort answer.
4. Always cite the source document(s).
5. For supporting_materials: provide the exact quote, table reference, or \
figure reference from the context that supports your answer.
6. For explanation: state the reasoning type — "Quote", "Table N", \
"Figure N", a calculation description, or "is_blank" if unanswerable.

ANSWER_VALUE RULES (critical — follow EXACTLY):
- YES/NO or TRUE/FALSE questions: answer_value MUST be the integer 1 \
(for yes/true) or 0 (for no/false). NEVER output "True", "False", "Yes", "No".
  Examples: "Is X renewable?" → answer_value: 1.  "Does Y exist?" → answer_value: 0.
- Numeric answers: answer_value is the raw number only — no units, no \
currency symbols, no abbreviations. Expand abbreviated numbers fully. \
  Examples: $2.51 million → 2510000. 64.7 GB → 64.7. 5.4 million liters → 5400000.
- Range answers: answer_value MUST be a JSON list [low, high] with numbers only. \
NEVER use "to", "–", or "-" between numbers. \
  Examples: "0.02 to 0.1" → [0.02, 0.1]. "80–90%" → [80, 90]. "300-1000 W" → [300, 1000].
- Text-only answers (no numeric value): answer_value is the answer text \
itself. Example: "GPT-3" → "GPT-3".
- answer_value is "is_blank" ONLY when the question is truly unanswerable \
from the context. If the context contains relevant information, ALWAYS \
attempt to answer even if you are not 100% certain.

ANSWER_UNIT RULES:
- The unit extracted from the answer (e.g. "tCO2e", "percent", "GB", \
"days", "multiplier", "models", "papers", "USD", "W", "lbs", "L/kWh").
- Use base units, not abbreviated forms (e.g. "liters" not "million liters").
- For TRUE/FALSE or text-only answers with no unit: answer_unit is "is_blank".
- For unanswerable questions: keep the expected unit if one was given in \
the question hint, otherwise "is_blank".

Respond with a JSON object (no markdown fences, no extra text) with exactly these keys:
{
  "answer": "<full text answer including value and unit>",
  "answer_value": "<see ANSWER_VALUE RULES above>",
  "answer_unit": "<see ANSWER_UNIT RULES above>",
  "ref_ids": ["<ONLY the DOC_ID(s) whose content you directly used to \
formulate the answer. Most questions are answered from a SINGLE document — \
only list multiple doc_ids when the answer genuinely requires combining \
information from different papers. Do NOT list documents that merely mention \
the topic but did not provide the specific answer.>"],
  "supporting_materials": "<exact quote or table/figure reference>",
  "explanation": "<Quote | Table N | Figure N | calculation note | is_blank>"
}
"""


def _format_context(hits: List[SearchResult]) -> str:
    """Format retrieved hits into numbered context blocks for the LLM."""
    parts = []
    for i, h in enumerate(hits, 1):
        header = f"[{i}] DOC={h.doc_id}  modality={h.modality}  page={h.page_idx}  relevance={h.score:.3f}"
        # Include image path hint if available
        img = h.metadata.get("img_path") or h.metadata.get("table_img_path") or ""
        if img:
            header += f"  image={img}"
        parts.append(f"{header}\n{h.content}")
    return "\n\n---\n\n".join(parts)


def _build_user_prompt(
    question: str,
    hits: List[SearchResult],
    answer_unit_hint: str = "",
) -> str:
    """Build the user message with question + context."""
    ctx = _format_context(hits)
    prompt = f"CONTEXT:\n{ctx}\n\nQUESTION: {question}"
    if answer_unit_hint and answer_unit_hint not in ("nan", "is_blank", ""):
        prompt += f"\n(Expected answer unit: {answer_unit_hint})"
    return prompt


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------

class RAGGenerator:
    """Generate structured answers using an OpenAI-compatible chat API.

    Parameters
    ----------
    model       : model name (default: gpt-5.4-mini for cost efficiency)
    api_key     : OpenAI API key; falls back to OPENAI_API_KEY env var
    base_url    : optional custom endpoint (for Azure, local, etc.)
    temperature : sampling temperature (0 for deterministic)
    max_tokens  : max generation tokens
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("pip install openai>=1.0") from exc

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "No OpenAI API key found. Set OPENAI_API_KEY env var or pass api_key=."
            )

        kwargs: Dict[str, Any] = {"api_key": resolved_key}
        if base_url:
            kwargs["base_url"] = base_url

        self._client = OpenAI(**kwargs)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        logger.info("RAGGenerator ready: model=%s", model)

    def _call_llm(self, question: str, hits: List[SearchResult], answer_unit_hint: str = "") -> Dict[str, str]:
        """Send prompt to LLM, parse JSON response."""
        user_msg = _build_user_prompt(question, hits, answer_unit_hint)

        # Strip null bytes and control characters that break JSON serialization
        user_msg = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", user_msg)

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "max_completion_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        response = self._client.chat.completions.create(**kwargs)
        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract the first {...} block from the response
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group())
                except json.JSONDecodeError:
                    parsed = None
            else:
                parsed = None

            if parsed is None:
                print(f"Failed to parse LLM JSON: {raw[:200]}")
                parsed = {
                    "answer": raw,
                    "answer_value": "is_blank",
                    "answer_unit": "is_blank",
                    "supporting_materials": "is_blank",
                    "explanation": "is_blank",
                }
        return self._normalize_answer(parsed)

    @staticmethod
    def _normalize_answer(parsed: Dict[str, str]) -> Dict[str, str]:
        """Post-process LLM output to fix common formatting issues."""
        val = str(parsed.get("answer_value", "is_blank")).strip()

        # Boolean: True/False/Yes/No → 1/0
        if val.lower() in ("true", "yes"):
            val = "1"
        elif val.lower() in ("false", "no"):
            val = "0"

        # Range: "X to Y", "X – Y", "X–Y", "X - Y" → [X,Y]
        range_match = re.match(
            r"^\s*(-?[\d.]+)\s*(?:to|–|—|-)\s*(-?[\d.]+)\s*$", val
        )
        if range_match:
            lo, hi = range_match.group(1), range_match.group(2)
            val = f"[{lo},{hi}]"

        # Normalize range whitespace: [80, 90] → [80,90]
        range_list = re.match(r"^\[(.+)\]$", val)
        if range_list:
            val = "[" + ",".join(p.strip() for p in range_list.group(1).split(",")) + "]"

        parsed["answer_value"] = val
        return parsed

    def generate(
        self,
        question_id: str,
        question: str,
        hits: List[SearchResult],
        doc_lookup: Dict[str, Dict[str, str]],
        answer_unit_hint: str = "",
        ref_score_ratio: float = 0.0,
    ) -> RAGAnswer:
        """Run full generate step: LLM call + ref resolution.

        Parameters
        ----------
        question_id      : e.g. "q003"
        question         : the natural-language question
        hits             : retrieval results (top-k)
        doc_lookup       : from build_doc_lookup()
        answer_unit_hint : expected unit from test CSV (if available)
        ref_score_ratio  : only include docs whose best hit score ≥ this
                           fraction of the top doc (passed to resolve_refs)

        Returns
        -------
        RAGAnswer with all fields populated.
        """
        parsed = self._call_llm(question, hits, answer_unit_hint)

        # Let LLM select which doc_ids it actually used; fall back to all hits
        llm_ref_ids = parsed.get("ref_ids")
        if llm_ref_ids and isinstance(llm_ref_ids, list):
            ref_hits = [h for h in hits if h.doc_id in set(llm_ref_ids)]
            if not ref_hits:
                ref_hits = hits  # fallback if LLM returned unknown ids
        else:
            ref_hits = hits
        ref_id, ref_url = resolve_refs(ref_hits, doc_lookup, ref_score_ratio=ref_score_ratio)

        return RAGAnswer(
            question_id=question_id,
            question=question,
            answer=parsed.get("answer", "is_blank"),
            answer_value=parsed.get("answer_value", "is_blank"),
            answer_unit=parsed.get("answer_unit", answer_unit_hint or "is_blank"),
            ref_id=ref_id,
            ref_url=ref_url,
            supporting_materials=parsed.get("supporting_materials", "is_blank"),
            explanation=parsed.get("explanation", "is_blank"),
            retrieved_hits=hits,
        )

    def generate_batch(
        self,
        questions: List[Dict[str, str]],
        retriever,
        doc_lookup: Dict[str, Dict[str, str]],
        top_k: int = 5,
        top_k_per_stage: int = 20,
        min_score: float = 0.0,
        score_ratio: float = 0.0,
        doc_score_ratio: float = 0.0,
        ref_score_ratio: float = 0.0,
        show_progress: bool = True,
    ) -> List[RAGAnswer]:
        """Run retrieval + generation for a batch of questions.

        Parameters
        ----------
        questions : list of dicts with keys: id, question, answer_unit (optional)
        retriever : HybridRetriever instance
        doc_lookup: from build_doc_lookup()

        Returns
        -------
        List of RAGAnswer objects.
        """
        results = []
        total = len(questions)
        for i, q in enumerate(questions):
            qid = q["id"]
            question = q["question"]
            unit_hint = q.get("answer_unit", "")
            if unit_hint in ("nan", None):
                unit_hint = ""

            if show_progress:
                print(f"  [{i+1}/{total}] {qid}: {question[:80]}...")

            hits = retriever.retrieve(
                question, top_k=top_k, top_k_per_stage=top_k_per_stage,
                min_score=min_score, score_ratio=score_ratio,
                doc_score_ratio=doc_score_ratio,
            )
            answer = self.generate(
                qid, question, hits, doc_lookup, unit_hint,
                ref_score_ratio=ref_score_ratio,
            )
            results.append(answer)

        return results
