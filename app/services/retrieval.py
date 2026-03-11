from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from app.services.profile_service import DerivedProfile

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - exercised in environments without the package
    SentenceTransformer = None


TOKEN_PATTERN = re.compile(r"[A-Za-z\u0900-\u097F]+")
GUIDANCE_FILE_CONFIG = (
    ("career_guidance.txt", "career", "en"),
    ("career_guidance_hi.txt", "career", "hi"),
    ("love_guidance.txt", "love", "en"),
    ("love_guidance_hi.txt", "love", "hi"),
    ("spiritual_guidance.txt", "spiritual", "en"),
    ("spiritual_guidance_hi.txt", "spiritual", "hi"),
    ("vedic_astrology.txt", "vedic", "en"),
    ("vedic_astrology_hi.txt", "vedic", "hi"),
)
TOPIC_KEYWORDS = {
    "career": ("career", "job", "work", "profession", "करियर", "नौकरी", "काम", "पेशा"),
    "love": ("love", "relationship", "romance", "partner", "प्यार", "प्रेम", "रिश्ता", "रिश्ते"),
    "spiritual": (
        "spiritual",
        "meditation",
        "intuition",
        "soul",
        "आध्यात्मिक",
        "ध्यान",
        "अंतर्ज्ञान",
    ),
}


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    metadata: Dict[str, str]
    score: float


@dataclass
class CorpusChunk:
    chunk_id: str
    text: str
    source: str
    metadata: Dict[str, str]
    lexical_vector: Dict[str, float] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


class RetrievalBackend:
    def search(
        self, query: str, profile: DerivedProfile, top_k: int = 3
    ) -> List[RetrievedChunk]:
        raise NotImplementedError


class LocalVectorRetrieval(RetrievalBackend):
    def __init__(self, data_dir: Union[str, Path]) -> None:
        self.data_dir = Path(data_dir)
        self.embedding_model_name = os.getenv(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.embedding_model = self._load_embedding_model()
        self.chunks = self._load_corpus()
        self.uses_dense_embeddings = self.embedding_model is not None

    def search(
        self, query: str, profile: DerivedProfile, top_k: int = 3
    ) -> List[RetrievedChunk]:
        expanded_query = self._expand_query(query, profile)
        query_embedding = self._encode_query(expanded_query)
        query_vector = self._lexical_vectorize(expanded_query)
        preferred_language_hits: List[RetrievedChunk] = []
        fallback_hits: List[RetrievedChunk] = []

        for chunk in self.chunks:
            if self._should_skip_chunk(chunk, profile):
                continue
            similarity = self._similarity_score(
                query_embedding=query_embedding,
                query_vector=query_vector,
                chunk=chunk,
            )
            score = round(
                similarity + self._metadata_bonus(chunk, query, profile),
                4,
            )
            if score < 0.05:
                continue
            hit = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                source=chunk.source,
                metadata=chunk.metadata,
                score=score,
            )
            if chunk.metadata.get("language", "en") == profile.preferred_language:
                preferred_language_hits.append(hit)
            else:
                fallback_hits.append(hit)

        preferred_language_hits.sort(key=lambda item: item.score, reverse=True)
        fallback_hits.sort(key=lambda item: item.score, reverse=True)
        if len(preferred_language_hits) >= top_k:
            return preferred_language_hits[:top_k]
        return (preferred_language_hits + fallback_hits)[:top_k]

    def _should_skip_chunk(self, chunk: CorpusChunk, profile: DerivedProfile) -> bool:
        if chunk.metadata.get("topic") != "zodiac":
            return False
        chunk_zodiac = chunk.metadata.get("zodiac", "").lower()
        return bool(chunk_zodiac) and chunk_zodiac != profile.zodiac.lower()

    def _load_embedding_model(self) -> Optional[SentenceTransformer]:
        if SentenceTransformer is None:
            return None
        try:
            return SentenceTransformer(self.embedding_model_name)
        except Exception:
            return None

    def _expand_query(self, query: str, profile: DerivedProfile) -> str:
        return " ".join(part for part in (query, profile.zodiac) if part)

    def _encode_query(self, text: str) -> Optional[List[float]]:
        if self.embedding_model is None:
            return None
        try:
            encoded = self.embedding_model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception:
            return None
        return self._as_float_list(encoded)

    def _similarity_score(
        self,
        query_embedding: Optional[List[float]],
        query_vector: Dict[str, float],
        chunk: CorpusChunk,
    ) -> float:
        if query_embedding is not None and chunk.embedding is not None:
            return self._dense_dot_product(query_embedding, chunk.embedding)
        return self._cosine_similarity(query_vector, chunk.lexical_vector)

    def _metadata_bonus(
        self, chunk: CorpusChunk, query: str, profile: DerivedProfile
    ) -> float:
        lowered_query = query.lower()
        bonus = 0.0
        zodiac = chunk.metadata.get("zodiac", "").lower()
        topic = chunk.metadata.get("topic", "").lower()
        planet = chunk.metadata.get("planet", "").lower()
        chunk_language = chunk.metadata.get("language", "en").lower()
        if zodiac and zodiac == profile.zodiac.lower():
            bonus += 0.2
        if topic and topic in lowered_query:
            bonus += 0.2
        if planet and planet in lowered_query:
            bonus += 0.25
        if topic in TOPIC_KEYWORDS and any(
            keyword in lowered_query for keyword in TOPIC_KEYWORDS[topic]
        ):
            bonus += 0.25
        if chunk_language == profile.preferred_language:
            bonus += 0.2
        return bonus

    def _load_corpus(self) -> List[CorpusChunk]:
        chunks: List[CorpusChunk] = []
        chunks.extend(self._load_zodiac_traits("zodiac_traits.json", "en"))
        chunks.extend(self._load_zodiac_traits("zodiac_traits_hi.json", "hi"))
        chunks.extend(self._load_planetary_impacts("planetary_impacts.json", "en"))
        chunks.extend(self._load_planetary_impacts("planetary_impacts_hi.json", "hi"))
        for filename, topic, language in GUIDANCE_FILE_CONFIG:
            chunks.extend(self._load_guidance_file(filename, topic, language))
        self._initialize_vectors(chunks)
        return chunks

    def _initialize_vectors(self, chunks: List[CorpusChunk]) -> None:
        texts = [chunk.text for chunk in chunks]
        for chunk in chunks:
            chunk.lexical_vector = self._lexical_vectorize(chunk.text)

        if self.embedding_model is None or not texts:
            return

        try:
            embeddings = self.embedding_model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception:
            return

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = self._as_float_list(embedding)

    def _load_zodiac_traits(self, filename: str, language: str) -> List[CorpusChunk]:
        path = self.data_dir / filename
        if not path.exists():
            return []
        payload = json.loads(path.read_text())
        chunks: List[CorpusChunk] = []
        for zodiac, traits in payload.items():
            text = (
                f"{zodiac}: personality {traits['personality']} "
                f"strengths {traits['strengths']} challenges {traits['challenges']}"
            )
            chunks.append(
                self._build_chunk(
                    self._chunk_id("zodiac", zodiac.lower(), language),
                    text,
                    path.name,
                    {"topic": "zodiac", "zodiac": zodiac, "language": language},
                )
            )
        return chunks

    def _load_planetary_impacts(self, filename: str, language: str) -> List[CorpusChunk]:
        path = self.data_dir / filename
        if not path.exists():
            return []
        payload = json.loads(path.read_text())
        chunks: List[CorpusChunk] = []
        for planet, description in payload.items():
            text = f"{planet}: {description}"
            chunks.append(
                self._build_chunk(
                    self._chunk_id("planet", planet.lower(), language),
                    text,
                    path.name,
                    {"topic": "planet", "planet": planet, "language": language},
                )
            )
        return chunks

    def _load_guidance_file(
        self, filename: str, topic: str, language: str
    ) -> List[CorpusChunk]:
        path = self.data_dir / filename
        if not path.exists():
            return []
        lines = [
            line.strip("- ").strip() for line in path.read_text().splitlines() if line.strip()
        ]
        return [
            self._build_chunk(
                self._chunk_id(topic, str(index), language),
                line,
                path.name,
                {"topic": topic, "language": language},
            )
            for index, line in enumerate(lines, start=1)
        ]

    def _build_chunk(
        self, chunk_id: str, text: str, source: str, metadata: Dict[str, str]
    ) -> CorpusChunk:
        return CorpusChunk(
            chunk_id=chunk_id,
            text=text,
            source=source,
            metadata=metadata,
        )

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

    def _dense_dot_product(
        self, left: Sequence[float], right: Sequence[float]
    ) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        return float(sum(left_item * right_item for left_item, right_item in zip(left, right)))

    def _as_float_list(self, values: Sequence[float]) -> List[float]:
        if hasattr(values, "tolist"):
            values = values.tolist()
        return [float(value) for value in values]

    def _chunk_id(self, prefix: str, suffix: str, language: str) -> str:
        if language == "en":
            return f"{prefix}_{suffix}"
        return f"{prefix}_{language}_{suffix}"
