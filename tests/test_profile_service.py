from datetime import date

from app.schemas import UserProfileInput
from app.services.profile_service import (
    calculate_age,
    derive_profile,
    determine_zodiac,
)


def test_determine_zodiac_for_august_date() -> None:
    assert determine_zodiac(date(1995, 8, 20)) == "Leo"


def test_calculate_age_for_future_date_returns_none() -> None:
    assert calculate_age(date(2999, 1, 1)) is None


def test_derive_profile_computes_chart_fields_for_known_place() -> None:
    profile = derive_profile(
        UserProfileInput(
            name="Ritika",
            birth_date=date(1995, 8, 20),
            birth_time="14:30",
            birth_place="Jaipur, India",
            preferred_language="hi",
        )
    )

    assert profile.zodiac == "Leo"
    assert profile.preferred_language == "hi"
    assert profile.chart_source == "computed"
    assert profile.location_source == "known-place-registry"
    assert profile.resolved_birth_place == "Jaipur, India"
    assert profile.birth_timezone == "Asia/Kolkata"
    assert profile.moon_sign == "Taurus"
    assert profile.ascendant == "Scorpio"
    assert profile.nakshatra == "Mrigashira"
    assert profile.natal_chart is not None
    assert len(profile.natal_chart.natal_planets) > 0
    assert len(profile.natal_chart.house_cusps) > 0


def test_derive_profile_chart_values_are_deterministic_for_same_input() -> None:
    user_profile = UserProfileInput(
        name="Ritika",
        birth_date=date(1995, 8, 20),
        birth_time="14:30",
        birth_place="Jaipur, India",
        preferred_language="en",
    )

    first = derive_profile(user_profile)
    second = derive_profile(user_profile)

    assert first.moon_sign == second.moon_sign
    assert first.ascendant == second.ascendant
    assert first.nakshatra == second.nakshatra
    assert first.chart_source == second.chart_source == "computed"


def test_derive_profile_falls_back_when_location_cannot_be_resolved(monkeypatch) -> None:
    monkeypatch.setattr("app.services.profile_service.resolve_birth_location", lambda _: None)

    profile = derive_profile(
        UserProfileInput(
            name="Ritika",
            birth_date=date(1995, 8, 20),
            birth_time="14:30",
            birth_place="Unknown Place",
            preferred_language="en",
        )
    )

    assert profile.chart_source == "heuristic"
    assert profile.birth_timezone is None
    assert profile.location_source is None
    assert profile.natal_chart is None
    assert "stub:" in (profile.nakshatra or "")
