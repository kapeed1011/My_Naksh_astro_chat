from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

try:
    from google import genai
except ImportError:  # pragma: no cover - exercised in environments without the package
    genai = None

from app.services.profile_service import DerivedProfile
from app.services.retrieval import RetrievedChunk
from app.services.astrology_timing_service import TimingInsight


@dataclass
class LLMResult:
    text: str
    used_model: str
    used_fallback: bool


class LLMService:
    def __init__(self) -> None:
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.api_key = os.getenv("GEMINI_API_KEY")
        self._cache: Dict[str, LLMResult] = {}
        self._client = (
            genai.Client(api_key=self.api_key)
            if self.api_key and genai is not None
            else None
        )

    def generate(
        self,
        prompt: str,
        language: str,
        profile: DerivedProfile,
        retrieved_chunks: List[RetrievedChunk],
        retrieval_decision: str,
        session_summary: str,
        timing_insight: TimingInsight,
    ) -> LLMResult:
        cache_key = "|".join(
            [
                language,
                profile.zodiac,
                retrieval_decision,
                prompt,
            ]
        )
        if cache_key in self._cache:
            return self._cache[cache_key]

        if self._client is not None:
            try:
                result = self._call_gemini(prompt)
                self._cache[cache_key] = result
                return result
            except Exception:
                pass

        result = self._fallback_response(
            language=language,
            profile=profile,
            retrieved_chunks=retrieved_chunks,
            retrieval_decision=retrieval_decision,
            session_summary=session_summary,
            timing_insight=timing_insight,
        )
        self._cache[cache_key] = result
        return result

    def _call_gemini(self, prompt: str) -> LLMResult:
        assert self._client is not None
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        text = (response.text or "").strip()
        return LLMResult(text=text, used_model=self.model_name, used_fallback=False)

    def _fallback_response(
        self,
        language: str,
        profile: DerivedProfile,
        retrieved_chunks: List[RetrievedChunk],
        retrieval_decision: str,
        session_summary: str,
        timing_insight: TimingInsight,
    ) -> LLMResult:
        context_sentences = self._preferred_context_sentences(
            language=language,
            retrieved_chunks=retrieved_chunks,
        )
        if retrieval_decision == "memory_only":
            if language == "hi":
                text = (
                    f"अब तक की बातचीत का सार यह है: {session_summary} "
                    f"मैं {profile.zodiac} स्वभाव और आपके दोहराए गए सवालों के बीच संबंध देखकर ही वही थीम फिर बता रहा हूं।"
                )
            else:
                text = (
                    f"Here is the conversation so far: {session_summary} "
                    f"I am repeating parts of the guidance only because your newer question overlaps with the same {profile.zodiac} pattern."
                )
        elif retrieval_decision == "clarification":
            if language == "hi":
                text = (
                    f"मैं आपकी {profile.zodiac} प्रोफाइल के आधार पर करियर, रिश्ते, तनाव या आध्यात्मिक दिशा पर मदद कर सकता हूं। "
                    "कृपया थोड़ा विशिष्ट सवाल पूछें।"
                )
            else:
                text = (
                    f"I can help with career, stress, relationships, or spiritual guidance using your {profile.zodiac} profile. "
                    "Ask a more specific astrology question to continue."
                )
        elif timing_insight.is_timing_question:
            text = self._timing_fallback_response(
                language=language,
                profile=profile,
                retrieved_chunks=retrieved_chunks,
                timing_insight=timing_insight,
            )
        else:
            dominant_topic = self._detect_primary_topic(retrieved_chunks)
            if language == "hi":
                opening = self._opening_line_hi(profile, dominant_topic)
                guidance = " ".join(context_sentences[:2])
                closing = "अपनी प्राथमिकताओं पर टिके रहकर धैर्य और स्पष्टता के साथ आगे बढ़ें।"
                text = " ".join(part for part in (opening, guidance, closing) if part)
            else:
                opening = self._opening_line_en(profile, dominant_topic)
                guidance = " ".join(context_sentences[:2])
                closing = "Steady decisions and patience will help you get the most from this phase."
                text = " ".join(part for part in (opening, guidance, closing) if part)
        return LLMResult(text=text.strip(), used_model="fallback-template", used_fallback=True)

    def _timing_fallback_response(
        self,
        language: str,
        profile: DerivedProfile,
        retrieved_chunks: List[RetrievedChunk],
        timing_insight: TimingInsight,
    ) -> str:
        guidance = " ".join(self._preferred_context_sentences(language, retrieved_chunks)[:2])
        if language == "hi":
            basis = "\n".join(f"- {signal}" for signal in timing_insight.basis_signals_hi)
            transit_details = "\n".join(f"- {aspect.description_hi}" for aspect in timing_insight.transit_aspects)
            return " ".join(
                part
                for part in (
                    self._opening_line_hi(profile, timing_insight.domain),
                    timing_insight.summary_hi,
                    basis,
                    transit_details,
                    guidance,
                    timing_insight.caution_hi,
                )
                if part
            )

        basis = "\n".join(f"- {signal}" for signal in timing_insight.basis_signals_en)
        transit_details = "\n".join(f"- {aspect.description_en}" for aspect in timing_insight.transit_aspects)
        return " ".join(
            part
            for part in (
                self._opening_line_en(profile, timing_insight.domain),
                timing_insight.summary_en,
                basis,
                transit_details,
                guidance,
                timing_insight.caution_en,
            )
            if part
        )

    def _preferred_context_sentences(
        self, language: str, retrieved_chunks: List[RetrievedChunk]
    ) -> List[str]:
        preferred_chunks = [
            chunk for chunk in retrieved_chunks if chunk.metadata.get("language") == language
        ]
        if not preferred_chunks:
            preferred_chunks = retrieved_chunks
        filtered_chunks = [
            chunk
            for chunk in preferred_chunks
            if chunk.metadata.get("topic") != "zodiac"
        ]
        if not filtered_chunks:
            filtered_chunks = preferred_chunks
        return [chunk.text for chunk in filtered_chunks[:2]]

    def _detect_primary_topic(self, retrieved_chunks: List[RetrievedChunk]) -> str:
        for chunk in retrieved_chunks:
            topic = chunk.metadata.get("topic", "")
            if topic in {"career", "love", "spiritual", "planet", "vedic"}:
                return topic
        return "general"

    def _opening_line_en(self, profile: DerivedProfile, topic: str) -> str:
        profile_hint = self._profile_hint_en(profile)
        if topic == "career":
            return f"{profile.name}, this month looks promising for your career path as a {profile.zodiac}.{profile_hint}"
        if topic == "marriage":
            return f"{profile.name}, for a {profile.zodiac}, relationship commitment tends to unfold through steady emotional clarity rather than sudden certainty.{profile_hint}"
        if topic == "love":
            return f"{profile.name}, this phase encourages emotional honesty in relationships for a {profile.zodiac}.{profile_hint}"
        if topic == "spiritual":
            return (
                f"{profile.name}, this is a reflective phase for inner balance and clarity for a {profile.zodiac}. "
                f"Your {self._nakshatra_label_en(profile)} {profile.nakshatra} adds a subtle theme of inner growth."
            )
        return f"{profile.name}, this phase encourages thoughtful, grounded choices for a {profile.zodiac}.{profile_hint}"

    def _opening_line_hi(self, profile: DerivedProfile, topic: str) -> str:
        profile_hint = self._profile_hint_hi(profile)
        if topic == "career":
            return f"{profile.zodiac} ऊर्जा के अनुसार यह महीना आपके करियर के लिए अवसर लेकर आ सकता है।{profile_hint}"
        if topic == "marriage":
            return f"{profile.zodiac} ऊर्जा के अनुसार विवाह और प्रतिबद्ध रिश्तों में प्रगति धीरे-धीरे स्पष्ट होने वाली होती है।{profile_hint}"
        if topic == "love":
            return f"{profile.zodiac} स्वभाव के लिए यह समय रिश्तों में भावनात्मक स्पष्टता बढ़ाने वाला हो सकता है।{profile_hint}"
        if topic == "spiritual":
            return (
                f"{profile.zodiac} ऊर्जा के अनुसार यह समय आंतरिक संतुलन और आत्मचिंतन के लिए उपयुक्त है। "
                f"आपका {self._nakshatra_label_hi(profile)} {profile.nakshatra} भी इसी दिशा को मजबूत करता है।"
            )
        return f"{profile.zodiac} ऊर्जा के अनुसार यह समय सोच-समझकर निर्णय लेने का संकेत देता है।{profile_hint}"

    def _profile_hint_en(self, profile: DerivedProfile) -> str:
        if not profile.moon_sign or not profile.ascendant:
            return ""
        if profile.chart_source == "computed":
            return f" Your computed moon sign is {profile.moon_sign}, and your computed ascendant is {profile.ascendant}."
        return (
            f" Your moon-sign fallback points to {profile.moon_sign}, and your ascendant fallback leans toward {profile.ascendant}."
        )

    def _profile_hint_hi(self, profile: DerivedProfile) -> str:
        if not profile.moon_sign or not profile.ascendant:
            return ""
        if profile.chart_source == "computed":
            return f" आपकी computed moon sign {profile.moon_sign} और computed ascendant {profile.ascendant} भी इसी दिशा का संकेत देती है।"
        return f" आपकी fallback moon sign {profile.moon_sign} और fallback ascendant {profile.ascendant} की दिशा भी इसी ओर इशारा करती है।"

    def _nakshatra_label_en(self, profile: DerivedProfile) -> str:
        return "computed nakshatra" if profile.chart_source == "computed" else "nakshatra fallback"

    def _nakshatra_label_hi(self, profile: DerivedProfile) -> str:
        return "computed nakshatra" if profile.chart_source == "computed" else "nakshatra fallback"
