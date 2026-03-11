from __future__ import annotations

from statistics import mean

from app.services.llm import LLMResult
from app.services.retrieval import RetrievedChunk


BLOCKED_PATTERNS = ("guaranteed", "certainly happen", "100%")


def apply_guardrails(result: LLMResult, language: str = "en") -> str:
    text = result.text.strip()
    for pattern in BLOCKED_PATTERNS:
        text = text.replace(pattern, "may")
    if language == "hi":
        disclaimer = (
            " यह चिंतनशील ज्योतिषीय मार्गदर्शन है, कोई निश्चित भविष्यवाणी नहीं।"
            if "निश्चित भविष्यवाणी" not in text
            else ""
        )
    else:
        disclaimer = (
            " This is reflective astrological guidance, not a certainty."
            if "not a certainty" not in text.lower()
            else ""
        )
    return f"{text}{disclaimer}".strip()


def estimate_confidence(
    retrieved_chunks: list[RetrievedChunk],
    used_fallback: bool,
    retrieval_decision: str,
    preferred_language: str,
) -> float:
    if retrieval_decision == "clarification":
        base_score = 0.38
    elif retrieval_decision == "memory_only":
        base_score = 0.56
    else:
        base_score = 0.34

    if retrieved_chunks:
        top_score = max(chunk.score for chunk in retrieved_chunks)
        avg_score = mean(chunk.score for chunk in retrieved_chunks)
        top_score_norm = min(top_score / 1.4, 1.0)
        avg_score_norm = min(avg_score / 1.1, 1.0)
        coverage = min(len(retrieved_chunks) / 3.0, 1.0)
        language_alignment = (
            sum(
                1
                for chunk in retrieved_chunks
                if chunk.metadata.get("language", preferred_language) == preferred_language
            )
            / len(retrieved_chunks)
        )
        topic_alignment = min(
            1.0,
            sum(1 for chunk in retrieved_chunks if chunk.metadata.get("topic")) / 2.0,
        )
        base_score += 0.24 * top_score_norm
        base_score += 0.16 * avg_score_norm
        base_score += 0.08 * coverage
        base_score += 0.08 * language_alignment
        base_score += 0.04 * topic_alignment
    else:
        base_score -= 0.08

    if used_fallback:
        base_score -= 0.15
    return max(0.2, min(0.95, round(base_score, 2)))
