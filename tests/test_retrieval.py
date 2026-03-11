from datetime import date
from pathlib import Path

from app.schemas import UserProfileInput
from app.services.profile_service import derive_profile
from app.services.prompts import decide_retrieval
from app.services.retrieval import LocalVectorRetrieval


def _build_profile(language: str = "en"):
    return derive_profile(
        UserProfileInput(
            name="Ritika",
            birth_date=date(1995, 8, 20),
            birth_time="14:30",
            birth_place="Jaipur, India",
            preferred_language=language,
            goals=["career growth"],
        )
    )


def test_decide_retrieval_for_summary_turn() -> None:
    assert decide_retrieval("Summarize what you've told me so far") == "memory_only"


def test_decide_retrieval_for_semantic_recap_turn() -> None:
    assert decide_retrieval("Can you remind me what you already said in this chat?") == "memory_only"


def test_decide_retrieval_for_reflective_question_uses_retrieval() -> None:
    assert decide_retrieval("When will I feel excited again in my life?") == "needs_retrieval"


def test_decide_retrieval_for_short_help_message_is_clarification() -> None:
    assert decide_retrieval("How can you help me?") == "clarification"


def test_retrieval_returns_career_context() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    retrieval = LocalVectorRetrieval(data_dir=data_dir)

    results = retrieval.search("What should I focus on in career this month?", _build_profile())

    assert results
    assert any("career" in item.chunk_id for item in results)
    assert all(item.metadata.get("language") == "en" for item in results)


def test_retrieval_returns_planet_context() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    retrieval = LocalVectorRetrieval(data_dir=data_dir)

    results = retrieval.search("Which planet is affecting my love life? Venus or Mars?", _build_profile())

    assert results
    assert any(item.metadata.get("planet") in {"Venus", "Mars"} for item in results)


def test_retrieval_supports_hindi_career_query() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    retrieval = LocalVectorRetrieval(data_dir=data_dir)

    results = retrieval.search(
        "मुझे इस महीने करियर में किस पर ध्यान देना चाहिए?",
        _build_profile(language="hi"),
    )

    assert results
    assert any(item.metadata.get("language") == "hi" for item in results)
    assert any("career_hi_" in item.chunk_id for item in results)


def test_retrieval_filters_out_wrong_zodiac_chunks() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    retrieval = LocalVectorRetrieval(data_dir=data_dir)

    results = retrieval.search("When will I be excited again in my life?", _build_profile())

    zodiac_hits = [item for item in results if item.metadata.get("topic") == "zodiac"]
    assert zodiac_hits
    assert all(item.metadata.get("zodiac") == "Leo" for item in zodiac_hits)
