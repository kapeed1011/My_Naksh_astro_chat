from __future__ import annotations

from collections.abc import Iterable
import math
import os
import re
from statistics import mean
from typing import Dict, List, Optional, Sequence

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - exercised in environments without the package
    SentenceTransformer = None

from app.services.memory_store import ConversationTurn
from app.services.profile_service import DerivedProfile
from app.services.retrieval import RetrievedChunk
from app.services.astrology_timing_service import TimingInsight


TOKEN_PATTERN = re.compile(r"[A-Za-z\u0900-\u097F]+")
INTENT_EXAMPLES = {
    "memory_only": [
        "Summarize what you have told me so far.",
        "Can you recap our conversation up to now?",
        "Why are you repeating this advice again?",
        "Remind me what you said earlier about my life.",
        "What have you already told me in this session?",
    ],
    "clarification": [
        "Hello",
        "Hi there",
        "What can you help me with?",
        "How can you guide me?",
        "Can you help me with astrology?",
    ],
    "needs_retrieval": [
        "Why is today stressful for me?",
        "What should I focus on in career this month?",
        "Which planet is affecting my love life?",
        "When will I feel excited again in life?",
        "What is my spiritual path right now?",
    ],
}
MEMORY_MIN_SCORE = 0.58
CLARIFICATION_MIN_SCORE = 0.62
CLARIFICATION_MAX_TOKENS = 8
NEEDS_RETRIEVAL_DEFAULT = "needs_retrieval"


class SemanticIntentRouter:
    def __init__(self) -> None:
        self.model_name = os.getenv(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.model = self._load_model()
        self.example_vectors = self._build_example_vectors()

    def decide(self, message: str) -> str:
        scores = self._intent_scores(message)
        tokens = TOKEN_PATTERN.findall(message.lower())

        if (
            scores["clarification"] >= CLARIFICATION_MIN_SCORE
            and len(tokens) <= CLARIFICATION_MAX_TOKENS
            and scores["clarification"] >= scores["memory_only"]
        ):
            return "clarification"

        if scores["memory_only"] >= MEMORY_MIN_SCORE and scores["memory_only"] > scores["needs_retrieval"]:
            return "memory_only"

        if scores["needs_retrieval"] >= max(scores["memory_only"], scores["clarification"]):
            return "needs_retrieval"

        return NEEDS_RETRIEVAL_DEFAULT

    def _load_model(self) -> Optional[SentenceTransformer]:
        if SentenceTransformer is None:
            return None
        try:
            return SentenceTransformer(self.model_name)
        except Exception:
            return None

    def _build_example_vectors(self) -> Dict[str, List[Sequence[float] | Dict[str, float]]]:
        vectors: Dict[str, List[Sequence[float] | Dict[str, float]]] = {}
        for intent, examples in INTENT_EXAMPLES.items():
            vectors[intent] = [self._encode(example) for example in examples]
        return vectors

    def _intent_scores(self, message: str) -> Dict[str, float]:
        query_vector = self._encode(message)
        scores: Dict[str, float] = {}
        for intent, vectors in self.example_vectors.items():
            similarities = [
                self._similarity(query_vector, example_vector)
                for example_vector in vectors
            ]
            if similarities:
                strongest_match = max(similarities)
                average_match = mean(similarities)
                scores[intent] = round((0.75 * strongest_match) + (0.25 * average_match), 4)
            else:
                scores[intent] = 0.0
        return scores

    def _encode(self, text: str) -> Sequence[float] | Dict[str, float]:
        if self.model is not None:
            try:
                encoded = self.model.encode(
                    text,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                if hasattr(encoded, "tolist"):
                    encoded = encoded.tolist()
                return [float(value) for value in encoded]
            except Exception:
                pass
        return self._lexical_vectorize(text)

    def _similarity(
        self,
        left: Sequence[float] | Dict[str, float],
        right: Sequence[float] | Dict[str, float],
    ) -> float:
        if isinstance(left, dict) and isinstance(right, dict):
            return self._cosine_similarity(left, right)
        if isinstance(left, dict) or isinstance(right, dict):
            return 0.0
        if not left or not right or len(left) != len(right):
            return 0.0
        return float(sum(left_item * right_item for left_item, right_item in zip(left, right)))

    def _lexical_vectorize(self, text: str) -> Dict[str, float]:
        tokens = TOKEN_PATTERN.findall(text.lower())
        if not tokens:
            return {}
        counts: Dict[str, float] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0.0) + 1.0
        norm = math.sqrt(sum(value * value for value in counts.values()))
        return {token: value / norm for token, value in counts.items()}

    def _cosine_similarity(
        self, left: Dict[str, float], right: Dict[str, float]
    ) -> float:
        if not left or not right:
            return 0.0
        return sum(left.get(token, 0.0) * right.get(token, 0.0) for token in left)


INTENT_ROUTER = SemanticIntentRouter()


def decide_retrieval(message: str) -> str:
    return INTENT_ROUTER.decide(message)


def build_prompt(
    message: str,
    profile: DerivedProfile,
    session_summary: str,
    recent_turns: Iterable[ConversationTurn],
    retrieved_chunks: list[RetrievedChunk],
    timing_insight: TimingInsight,
) -> str:
    recent_block = "\n".join(
        f"- User: {turn.user_message}\n  Assistant: {turn.assistant_message}"
        for turn in recent_turns
    )
    context_block = "\n".join(
        f"- [{chunk.chunk_id}] {chunk.text}" for chunk in retrieved_chunks
    ) or "- No retrieved context."
    timing_block = _timing_block(timing_insight, profile.preferred_language)

    response_language = "Hindi" if profile.preferred_language == "hi" else "English"

    return f"""
You are an astrology insight assistant. Be clear that the guidance is reflective and not deterministic.
Personalize the answer using the user's zodiac sign and available profile fields.
Use moon sign, ascendant, and nakshatra as computed chart signals when the profile says the chart source is computed. Otherwise treat them as heuristic fallbacks.
If the user asks a recap or asks why something is repeated, rely on memory and explain the connection to previous turns.
If retrieved context is available, ground the answer in that context and avoid inventing unsupported facts.
If timing analysis is available for a "when" question, use it as a soft timeframe window. Never claim an exact guaranteed date.
Respond fully in {response_language}. Do not mix languages in the final answer.
Keep the answer concise, natural, and supportive in 3-5 sentences.

User profile:
- Name: {profile.name}
- Zodiac: {profile.zodiac}
- Birth date: {profile.birth_date}
- Birth time: {profile.birth_time}
- Birth place: {profile.birth_place}
- Resolved birth place: {profile.resolved_birth_place}
- Location source: {profile.location_source}
- Birth timezone: {profile.birth_timezone}
- Chart source: {profile.chart_source}
- Coordinates: {profile.latitude}, {profile.longitude}
- Moon sign: {profile.moon_sign}
- Ascendant: {profile.ascendant}
- Nakshatra: {profile.nakshatra}
- Natal Planets: {profile.natal_chart.natal_planets if profile.natal_chart else 'N/A'}
- House Cusps: {profile.natal_chart.house_cusps if profile.natal_chart else 'N/A'}
- Age: {profile.age}
- Preferred language: {profile.preferred_language}

Conversation summary:
{session_summary}

Recent turns:
{recent_block or "- No recent turns."}

Retrieved grounding context:
{context_block}

Timing analysis:
{timing_block}

Current user message:
{message}

Write a concise but reasoned response.
""".strip()


def _timing_block(timing_insight: TimingInsight, language: str) -> str:
    if not timing_insight.is_timing_question:
        return "- No timing analysis."

    if language == "hi":
        basis = "\n".join(f"- {signal}" for signal in timing_insight.basis_signals_hi)
        transit_details = "\n".join(f"- {aspect.description_hi}" for aspect in timing_insight.transit_aspects)
        return (
            f"- Domain: {timing_insight.domain}\n"
            f"- Summary: {timing_insight.summary_hi}\n"
            f"- Basis:\n{basis}\n"
            f"- Transits:\n{transit_details}\n"
            f"- Caution: {timing_insight.caution_hi}"
        )

    basis = "\n".join(f"- {signal}" for signal in timing_insight.basis_signals_en)
    transit_details = "\n".join(f"- {aspect.description_en}" for aspect in timing_insight.transit_aspects)
    return (
        f"- Domain: {timing_insight.domain}\n"
        f"- Summary: {timing_insight.summary_en}\n"
        f"- Basis:\n{basis}\n"
        f"- Transits:\n{transit_details}\n"
        f"- Caution: {timing_insight.caution_en}"
    )
