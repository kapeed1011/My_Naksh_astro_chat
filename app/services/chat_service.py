from __future__ import annotations

from app.schemas import ChatRequest, ChatResponse
from app.services.guardrails import apply_guardrails, estimate_confidence
from app.services.llm import LLMService
from app.services.memory_store import InMemorySessionStore
from app.services.profile_service import derive_profile
from app.services.prompts import build_prompt, decide_retrieval
from app.services.retrieval import LocalVectorRetrieval, RetrievedChunk
from app.services.astrology_timing_service import build_timing_insight


class ChatService:
    def __init__(
        self,
        retrieval_service: LocalVectorRetrieval,
        llm_service: LLMService,
        memory_store: InMemorySessionStore,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service
        self.memory_store = memory_store

    def handle_chat(self, request: ChatRequest) -> ChatResponse:
        profile = derive_profile(request.user_profile)
        session = self.memory_store.get_or_create(request.session_id)
        recent_turns = self.memory_store.recent_turns(request.session_id)
        retrieval_decision = decide_retrieval(request.message)
        timing_insight = build_timing_insight(request.message, profile, profile.natal_chart)

        retrieved_chunks: list[RetrievedChunk] = []
        if retrieval_decision == "needs_retrieval":
            retrieved_chunks = self.retrieval_service.search(request.message, profile)

        prompt = build_prompt(
            message=request.message,
            profile=profile,
            session_summary=session.running_summary,
            recent_turns=recent_turns,
            retrieved_chunks=retrieved_chunks,
            timing_insight=timing_insight,
        )
        llm_result = self.llm_service.generate(
            prompt=prompt,
            language=profile.preferred_language,
            profile=profile,
            retrieved_chunks=retrieved_chunks,
            retrieval_decision=retrieval_decision,
            session_summary=session.running_summary,
            timing_insight=timing_insight,
        )
        safe_text = apply_guardrails(llm_result, language=profile.preferred_language)
        updated_session = self.memory_store.append_turn(
            session_id=request.session_id,
            user_message=request.message,
            assistant_message=safe_text,
            context_used=[chunk.chunk_id for chunk in retrieved_chunks],
        )
        return ChatResponse(
            response=safe_text,
            context_used=[chunk.chunk_id for chunk in retrieved_chunks],
            zodiac=profile.zodiac,
            retrieval_decision=retrieval_decision,
            confidence=estimate_confidence(
                retrieved_chunks=retrieved_chunks,
                used_fallback=llm_result.used_fallback,
                retrieval_decision=retrieval_decision,
                preferred_language=profile.preferred_language,
            ),
            language=profile.preferred_language,
            session_summary=updated_session.running_summary,
        )
