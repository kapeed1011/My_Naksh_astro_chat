from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from app.schemas import ChatRequest, ChatResponse
from app.services.chat_service import ChatService
from app.services.llm import LLMService
from app.services.memory_store import InMemorySessionStore
from app.services.retrieval import LocalVectorRetrieval


def create_app() -> FastAPI:
    app = FastAPI(title="Astro Conversational Insight Agent", version="0.1.0")

    data_dir = Path(__file__).resolve().parents[1] / "data"
    retrieval_service = LocalVectorRetrieval(data_dir=data_dir)
    llm_service = LLMService()
    memory_store = InMemorySessionStore()
    chat_service = ChatService(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        memory_store=memory_store,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        return chat_service.handle_chat(request)

    return app


app = create_app()
