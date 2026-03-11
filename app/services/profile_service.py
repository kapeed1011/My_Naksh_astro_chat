from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

from app.schemas import UserProfileInput
from app.services.chart_service import compute_chart
from app.services.location_service import resolve_birth_location


ZODIAC_BOUNDARIES = (
    ((1, 20), "Aquarius"),
    ((2, 19), "Pisces"),
    ((3, 21), "Aries"),
    ((4, 20), "Taurus"),
    ((5, 21), "Gemini"),
    ((6, 21), "Cancer"),
    ((7, 23), "Leo"),
    ((8, 23), "Virgo"),
    ((9, 23), "Libra"),
    ((10, 23), "Scorpio"),
    ((11, 22), "Sagittarius"),
    ((12, 22), "Capricorn"),
)
SIDEREAL_ORDER = [
    "Aries",
    "Taurus",
    "Gemini",
    "Cancer",
    "Leo",
    "Virgo",
    "Libra",
    "Scorpio",
    "Sagittarius",
    "Capricorn",
    "Aquarius",
    "Pisces",
]
NAKSHATRA_MAPPING_PATH = Path(__file__).resolve().parents[2] / "data" / "nakshatra_mapping.json"


@dataclass
class DerivedProfile:
    name: str
    zodiac: str
    birth_date: str
    birth_time: str
    birth_place: str
    preferred_language: str
    age: Optional[int]
    moon_sign: Optional[str]
    ascendant: Optional[str]
    nakshatra: Optional[str]
    chart_source: str
    birth_timezone: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]
    resolved_birth_place: Optional[str]
    location_source: Optional[str]
    natal_chart: Optional[ComputedChart] = None

    def to_prompt_dict(self) -> Dict[str, object]:
        return asdict(self)


def determine_zodiac(birth_date: date) -> str:
    month_day = (birth_date.month, birth_date.day)
    zodiac = "Capricorn"
    for boundary, sign in ZODIAC_BOUNDARIES:
        if month_day >= boundary:
            zodiac = sign
    return zodiac


def calculate_age(birth_date: date) -> Optional[int]:
    today = datetime.utcnow().date()
    if birth_date > today:
        return None
    years = today.year - birth_date.year
    has_had_birthday = (today.month, today.day) >= (birth_date.month, birth_date.day)
    return years if has_had_birthday else years - 1


def derive_stub_moon_sign(user_profile: UserProfileInput, zodiac: str) -> str:
    zodiac_index = SIDEREAL_ORDER.index(zodiac)
    offset = (user_profile.birth_date.day + _hour_value(user_profile.birth_time)) % len(SIDEREAL_ORDER)
    return SIDEREAL_ORDER[(zodiac_index + offset) % len(SIDEREAL_ORDER)]


def derive_stub_ascendant(user_profile: UserProfileInput) -> str:
    place_weight = sum(ord(char) for char in user_profile.birth_place.lower() if char.isalpha())
    offset = (place_weight + _hour_value(user_profile.birth_time)) % len(SIDEREAL_ORDER)
    return SIDEREAL_ORDER[offset]


def derive_stub_nakshatra(user_profile: UserProfileInput) -> str:
    try:
        mapping = json.loads(NAKSHATRA_MAPPING_PATH.read_text())
    except Exception:
        mapping = {
            "Ashwini": "Fast-moving, healing, initiative, beginnings.",
            "Bharani": "Willpower, endurance, transformation, intensity.",
            "Krittika": "Fiery resolve, truth-seeking, purification, protection.",
            "Rohini": "Growth, beauty, nourishment, creativity.",
        }
    names = list(mapping.keys())
    index = (user_profile.birth_date.month + user_profile.birth_date.day) % len(names)
    name = names[index]
    return f"{name} (stub: {mapping[name]})"


def _hour_value(birth_time: str) -> int:
    hour_text, _, minute_text = birth_time.partition(":")
    hour = int(hour_text)
    minute = int(minute_text or "0")
    return hour + (1 if minute >= 30 else 0)


def derive_profile(user_profile: UserProfileInput) -> DerivedProfile:
    zodiac = determine_zodiac(user_profile.birth_date)
    age = calculate_age(user_profile.birth_date)
    moon_sign = derive_stub_moon_sign(user_profile, zodiac)
    ascendant = derive_stub_ascendant(user_profile)
    nakshatra = derive_stub_nakshatra(user_profile)
    chart_source = "heuristic"
    birth_timezone = None
    latitude = None
    longitude = None
    resolved_birth_place = None
    location_source = None
    natal_chart = None

    resolved_location = resolve_birth_location(user_profile.birth_place)
    if resolved_location is not None:
        birth_timezone = resolved_location.timezone_name
        latitude = resolved_location.latitude
        longitude = resolved_location.longitude
        resolved_birth_place = resolved_location.place_name
        location_source = resolved_location.source
        try:
            chart = compute_chart(
                birth_date=user_profile.birth_date,
                birth_time=user_profile.birth_time,
                latitude=resolved_location.latitude,
                longitude=resolved_location.longitude,
                timezone_name=resolved_location.timezone_name,
            )
        except Exception as e:
            print(f"DEBUG: Error computing chart: {e}")
            chart = None
        else:
            moon_sign = chart.moon_sign
            ascendant = chart.ascendant
            nakshatra = chart.nakshatra
            chart_source = "computed"
            natal_chart = chart

    return DerivedProfile(
        name=user_profile.name,
        zodiac=zodiac,
        birth_date=user_profile.birth_date.isoformat(),
        birth_time=user_profile.birth_time,
        birth_place=user_profile.birth_place,
        preferred_language=user_profile.preferred_language,
        age=age,
        moon_sign=moon_sign,
        ascendant=ascendant,
        nakshatra=nakshatra,
        chart_source=chart_source,
        birth_timezone=birth_timezone,
        latitude=latitude,
        longitude=longitude,
        resolved_birth_place=resolved_birth_place,
        location_source=location_source,
        natal_chart=natal_chart,
    )
