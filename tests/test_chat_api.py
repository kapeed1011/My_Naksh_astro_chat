import re

from fastapi.testclient import TestClient

from app.main import create_app


def _payload(message: str, language: str = "en") -> dict:
    return {
        "session_id": "abc-123",
        "message": message,
        "user_profile": {
            "name": "Ritika",
            "birth_date": "1995-08-20",
            "birth_time": "14:30",
            "birth_place": "Jaipur, India",
            "preferred_language": language,
            "goals": ["career growth"],
        },
    }


def test_chat_endpoint_returns_personalized_response() -> None:
    client = TestClient(create_app())

    response = client.post("/chat", json=_payload("How will my month be in career?"))

    assert response.status_code == 200
    body = response.json()
    assert body["zodiac"] == "Leo"
    assert body["retrieval_decision"] == "needs_retrieval"
    assert body["context_used"]
    assert body["confidence"] > 0
    assert not any(context.startswith("career_hi_") for context in body["context_used"])
    assert not re.search(r"[\u0900-\u097F]", body["response"])
    assert "computed moon sign" in body["response"]


def test_chat_endpoint_uses_memory_for_summary_turn() -> None:
    client = TestClient(create_app())

    first = client.post("/chat", json=_payload("Why is today stressful for me?"))
    assert first.status_code == 200

    second = client.post("/chat", json=_payload("Summarize what you've told me so far"))

    assert second.status_code == 200
    body = second.json()
    assert body["retrieval_decision"] == "memory_only"
    assert "Turn 1:" in body["session_summary"]


def test_chat_endpoint_supports_hindi_toggle() -> None:
    client = TestClient(create_app())

    response = client.post("/chat", json=_payload("How will my month be in career?", language="hi"))

    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "hi"
    assert body["response"]
    assert re.search(r"[\u0900-\u097F]", body["response"])


def test_chat_endpoint_prefers_hindi_retrieval_context() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/chat",
        json=_payload("मुझे इस महीने करियर में किस पर ध्यान देना चाहिए?", language="hi"),
    )

    assert response.status_code == 200
    body = response.json()
    assert any(context.startswith("career_hi_") for context in body["context_used"])
    assert not any(context == "career_1" for context in body["context_used"])


def test_chat_endpoint_returns_soft_timing_window_for_marriage_question() -> None:
    client = TestClient(create_app())

    response = client.post("/chat", json=_payload("When will I get married?"))

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_decision"] == "needs_retrieval"
    assert "between" in body["response"]
    assert re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December) \d{4}", body["response"])
    assert "exact guarantee" in body["response"]


def test_chat_endpoint_returns_transit_based_timing_for_career_question() -> None:
    client = TestClient(create_app())

    response = client.post("/chat", json=_payload("When will my career be favorable?"))

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_decision"] == "needs_retrieval"
    assert "between" in body["response"]
    assert re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December) \d{4}", body["response"])
    assert "transit" in body["response"].lower()
    assert "exact guarantee" in body["response"]
