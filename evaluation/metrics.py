"""Deterministic metric helpers and explicitly human-reviewed RAG equivalents."""
from __future__ import annotations

import re

from evaluation.common import normalize_text, token_f1


def evidence_metrics(context: str, evidence: list[str]) -> tuple[float | None, float | None, list[str]]:
    """Exact phrase evidence coverage as reproducible Context Precision/Recall proxies."""
    evidence = [str(item).strip() for item in evidence if str(item).strip()]
    if not evidence:
        return None, None, []
    normalized_context = normalize_text(context)
    hits = [item for item in evidence if normalize_text(item) in normalized_context]
    context_chunks = [chunk for chunk in context.split("\n\n") if chunk.strip()]
    relevant_chunks = sum(
        any(normalize_text(item) in normalize_text(chunk) for item in evidence)
        for chunk in context_chunks
    )
    precision = relevant_chunks / len(context_chunks) if context_chunks else 0.0
    recall = len(hits) / len(evidence)
    return precision, recall, hits


ABSTENTION = re.compile(
    r"(?:could not find|not found|not specified in the transcript|no information (?:is )?available|the transcript does not (?:say|mention|specify))",
    re.I,
)


def is_abstention(answer: str) -> bool:
    return bool(ABSTENTION.search(answer or ""))


def answer_correctness_proxy(answer: str, reference: str) -> tuple[float, float, float]:
    """Token-overlap PRF against a manually verified answer (not full RAGAS correctness)."""
    return token_f1(answer, reference)


def manual_faithfulness(claim_judgments: list[dict]) -> float | None:
    """Fraction of answer claims manually marked supported; no auto-judge is used."""
    if not claim_judgments:
        return None
    supported = [item for item in claim_judgments if isinstance(item.get("supported"), bool)]
    if not supported:
        return None
    return sum(item["supported"] for item in supported) / len(supported)
