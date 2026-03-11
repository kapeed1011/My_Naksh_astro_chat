from datetime import date

from app.schemas import UserProfileInput
from app.services.profile_service import derive_profile
from app.services.astrology_timing_service import build_timing_insight


def _profile():
    return derive_profile(
        UserProfileInput(
            name="Deepak",
            birth_date=date(1996, 3, 10),
            birth_time="14:30",
            birth_place="Jaipur, India",
            preferred_language="en",
            goals=["marriage clarity"],
        )
    )


def test_build_timing_insight_detects_marriage_question() -> None:
    profile = _profile()
    natal_chart = profile.natal_chart
    assert natal_chart is not None
    insight = build_timing_insight("When will I get married?", profile, natal_chart)

    assert insight.is_timing_question is True
    assert insight.domain == "marriage"
    assert insight.window_start
    assert insight.window_end
    assert "marriage timing window" in insight.summary_en
    assert insight.basis_signals_en


def test_build_timing_insight_ignores_non_timing_question() -> None:
    insight = build_timing_insight("Why is today stressful for me?", _profile(), None)

    assert insight.is_timing_question is False
    assert insight.summary_en == ""


def test_build_timing_insight_returns_transit_aspects_with_natal_chart() -> None:
    profile = _profile()
    natal_chart = profile.natal_chart
    assert natal_chart is not None

    insight = build_timing_insight("When will my career be favorable?", profile, natal_chart)

    assert insight.is_timing_question is True
    assert insight.domain == "career"
    assert insight.window_start
    assert insight.window_end
    assert "soft career timing window" in insight.summary_en
    assert any("transiting" in s for s in insight.basis_signals_en)
    assert len(insight.transit_aspects) > 0
    assert insight.transit_aspects[0].planet
    assert insight.transit_aspects[0].aspect_type
    assert insight.transit_aspects[0].description_en
