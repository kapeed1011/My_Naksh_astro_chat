from __future__ import annotations

from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class UserProfileInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=100)
    birth_date: date
    birth_time: str = Field(..., pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    birth_place: str = Field(..., min_length=2, max_length=200)
    preferred_language: Literal["en", "hi"] = "en"
    # gender: Optional[str] = Field(default=None, max_length=50)
    # goals: List[str] = Field(default_factory=list)

    # @field_validator("goals")
    # @classmethod
    # def normalize_goals(cls, value: List[str]) -> List[str]:
    #     return [goal.strip() for goal in value if goal.strip()]


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=1000)
    user_profile: UserProfileInput


class ChatResponse(BaseModel):
    response: str
    context_used: List[str]
    zodiac: str
    retrieval_decision: Literal["needs_retrieval", "memory_only", "clarification"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    language: Literal["en", "hi"]
    session_summary: str
