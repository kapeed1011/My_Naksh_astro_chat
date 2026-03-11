from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ConversationTurn:
    user_message: str
    assistant_message: str
    context_used: List[str]


@dataclass
class SessionMemory:
    session_id: str
    turns: List[ConversationTurn] = field(default_factory=list)
    running_summary: str = "No prior conversation yet."


class InMemorySessionStore:
    def __init__(self) -> None:
        self._sessions: Dict[str, SessionMemory] = {}

    def get_or_create(self, session_id: str) -> SessionMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionMemory(session_id=session_id)
        return self._sessions[session_id]

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        context_used: List[str],
    ) -> SessionMemory:
        session = self.get_or_create(session_id)
        session.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_message=assistant_message,
                context_used=context_used,
            )
        )
        session.running_summary = self._build_summary(session.turns)
        return session

    def recent_turns(self, session_id: str, limit: int = 4) -> List[ConversationTurn]:
        session = self.get_or_create(session_id)
        return session.turns[-limit:]

    def _build_summary(self, turns: List[ConversationTurn]) -> str:
        if not turns:
            return "No prior conversation yet."
        summary_parts: List[str] = []
        for index, turn in enumerate(turns[-4:], start=1):
            summary_parts.append(
                f"Turn {index}: User asked '{turn.user_message}'. "
                f"Assistant replied '{turn.assistant_message}'."
            )
        return " ".join(summary_parts)
