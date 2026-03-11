from app.services.guardrails import estimate_confidence
from app.services.retrieval import RetrievedChunk


def _chunk(chunk_id: str, score: float, language: str = "en", topic: str = "career") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="sample text",
        source="sample.txt",
        metadata={"language": language, "topic": topic},
        score=score,
    )


def test_confidence_varies_with_retrieval_strength() -> None:
    strong_chunks = [
        _chunk("career_1", 1.05),
        _chunk("career_2", 0.92),
        _chunk("career_3", 0.83),
    ]
    weak_chunks = [
        _chunk("career_1", 0.28),
        _chunk("career_2", 0.21),
    ]

    strong_score = estimate_confidence(
        retrieved_chunks=strong_chunks,
        used_fallback=False,
        retrieval_decision="needs_retrieval",
        preferred_language="en",
    )
    weak_score = estimate_confidence(
        retrieved_chunks=weak_chunks,
        used_fallback=False,
        retrieval_decision="needs_retrieval",
        preferred_language="en",
    )

    assert strong_score > weak_score


def test_confidence_penalizes_fallback_and_language_mismatch() -> None:
    aligned_chunks = [
        _chunk("love_1", 0.95, language="en", topic="love"),
        _chunk("love_2", 0.87, language="en", topic="love"),
        _chunk("love_3", 0.81, language="en", topic="love"),
    ]
    mixed_language_chunks = [
        _chunk("love_1", 0.95, language="hi", topic="love"),
        _chunk("love_2", 0.87, language="en", topic="love"),
        _chunk("love_3", 0.81, language="hi", topic="love"),
    ]

    aligned_score = estimate_confidence(
        retrieved_chunks=aligned_chunks,
        used_fallback=False,
        retrieval_decision="needs_retrieval",
        preferred_language="en",
    )
    fallback_score = estimate_confidence(
        retrieved_chunks=aligned_chunks,
        used_fallback=True,
        retrieval_decision="needs_retrieval",
        preferred_language="en",
    )
    mixed_language_score = estimate_confidence(
        retrieved_chunks=mixed_language_chunks,
        used_fallback=False,
        retrieval_decision="needs_retrieval",
        preferred_language="en",
    )

    assert aligned_score > fallback_score
    assert aligned_score > mixed_language_score


def test_confidence_for_memory_and_clarification_is_lower_than_strong_retrieval() -> None:
    retrieval_score = estimate_confidence(
        retrieved_chunks=[_chunk("spiritual_1", 0.9, topic="spiritual")],
        used_fallback=False,
        retrieval_decision="needs_retrieval",
        preferred_language="en",
    )
    memory_score = estimate_confidence(
        retrieved_chunks=[],
        used_fallback=False,
        retrieval_decision="memory_only",
        preferred_language="en",
    )
    clarification_score = estimate_confidence(
        retrieved_chunks=[],
        used_fallback=False,
        retrieval_decision="clarification",
        preferred_language="en",
    )

    assert retrieval_score > memory_score > clarification_score
