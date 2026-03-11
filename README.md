# Astro Conversational Insight Agent

A FastAPI service that combines zodiac-based personalization, session memory, and a lightweight multilingual retrieval layer for astrology conversations.

## Features

- `POST /chat` endpoint with request validation
- Mandatory zodiac derivation from birth date
- Real moon sign, ascendant, and nakshatra computation for known/geocoded birth places, with heuristic fallback when resolution fails
- In-memory session memory keyed by `session_id`
- In-memory retrieval over English and Hindi astrology corpus files using multilingual sentence-transformer embeddings
- Soft timing-window guidance for marriage, love, career, and general "when" questions
- Gemini generation path with deterministic fallback
- Hindi output toggle via `preferred_language`
- Confidence score and retrieval metadata in responses

## Project Structure

```text
app/
  main.py
  schemas.py
  services/
data/
  career_guidance_hi.txt
  love_guidance_hi.txt
  spiritual_guidance_hi.txt
  vedic_astrology_hi.txt
  zodiac_traits_hi.json
  planetary_impacts_hi.json
tests/
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Configuration

Set your environment variables before running the app:

```bash
export GEMINI_API_KEY="your-gemini-key"
export GEMINI_MODEL="gemini-2.0-flash"
```

## Run

```bash
uvicorn app.main:app --reload
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Example Request

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "abc-123",
    "message": "How will my month be in career?",
    "user_profile": {
      "name": "Ritika",
      "birth_date": "1995-08-20",
      "birth_time": "14:30",
      "birth_place": "Jaipur, India",
      "preferred_language": "hi",
      "goals": ["career growth"]
    }
  }'
```

## Example Response

```json
{
  "response": "Leo ऊर्जा के अनुसार अभी आपका ध्यान संतुलित निर्णय और भावनात्मक स्पष्टता पर रहना चाहिए...",
  "context_used": ["career_1", "zodiac_leo"],
  "zodiac": "Leo",
  "retrieval_decision": "needs_retrieval",
  "confidence": 0.71,
  "language": "hi",
  "session_summary": "Turn 1: User asked ..."
}
```

## Notes

- If `OPENAI_API_KEY` is missing or the provider call fails, the app uses a template-based fallback response path.
- If `GEMINI_API_KEY` is missing or the provider call fails, the app uses a template-based fallback response path.
- Retrieval uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` in memory by default, with lexical fallback if the package or model is unavailable.
- The corpus is indexed in both English and Hindi so Hindi queries can retrieve Hindi grounding snippets directly.
- Retrieval now prefers chunks that match `preferred_language`, so English and Hindi responses stay language-consistent.
- The profile pipeline now resolves birth place to coordinates and timezone, then computes moon sign, ascendant, and nakshatra with Swiss Ephemeris. If location resolution fails, the app falls back to deterministic heuristic signals.
- Now, the app offers enhanced astrological timing insights for questions related to marriage, love, career, and general life events. Instead of simple heuristics, it computes these timing windows by analyzing planetary transits against the user's natal chart (which includes planetary positions and house cusps). This provides a more nuanced and astrologically grounded response.
- The retriever keeps embeddings in memory because the current corpus is small; FAISS or ChromaDB can be added later without changing the API contract.
- The service is intended for reflective guidance and avoids deterministic claims.

## Tests

```bash
python3 -m pytest
```
