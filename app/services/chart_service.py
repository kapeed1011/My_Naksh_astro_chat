from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from typing import Dict, List
from zoneinfo import ZoneInfo

try:
    import swisseph as swe
except ImportError:  # pragma: no cover - exercised when dependency is unavailable
    swe = None


SIDEREAL_ORDER: List[str] = [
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


NAKSHATRA_NAMES: List[str] = [
    "Ashwini",
    "Bharani",
    "Krittika",
    "Rohini",
    "Mrigashira",
    "Ardra",
    "Punarvasu",
    "Pushya",
    "Ashlesha",
    "Magha",
    "Purva Phalguni",
    "Uttara Phalguni",
    "Hasta",
    "Chitra",
    "Swati",
    "Vishakha",
    "Anuradha",
    "Jyeshtha",
    "Mula",
    "Purva Ashadha",
    "Uttara Ashadha",
    "Shravana",
    "Dhanishta",
    "Shatabhisha",
    "Purva Bhadrapada",
    "Uttara Bhadrapada",
    "Revati",
]
NAKSHATRA_SPAN = 360.0 / 27.0


@dataclass
class ComputedChart:
    moon_sign: str
    ascendant: str
    nakshatra: str
    julian_day_ut: float
    natal_planets: Dict[str, float]
    house_cusps: List[float]


PLANET_SWE_IDS = {
    "Sun": swe.SUN,
    "Moon": swe.MOON,
    "Mercury": swe.MERCURY,
    "Venus": swe.VENUS,
    "Mars": swe.MARS,
    "Jupiter": swe.JUPITER,
    "Saturn": swe.SATURN,
    "Rahu": swe.TRUE_NODE, # North Node of Moon
    "Ketu": swe.TRUE_NODE, # Ketu is 180 degrees from Rahu
}


@lru_cache(maxsize=256)
def compute_chart(
    birth_date: date,
    birth_time: str,
    latitude: float,
    longitude: float,
    timezone_name: str,
) -> ComputedChart:
    if swe is None:
        raise RuntimeError("Swiss Ephemeris is not available.")

    local_dt = _localized_birth_datetime(birth_date, birth_time, timezone_name)
    utc_dt = local_dt.astimezone(timezone.utc)
    ut_hours = utc_dt.hour + (utc_dt.minute / 60.0) + (utc_dt.second / 3600.0)
    julian_day_ut = swe.julday(utc_dt.year, utc_dt.month, utc_dt.day, ut_hours)

    swe.set_sid_mode(swe.SIDM_LAHIRI)
    flags = swe.FLG_SIDEREAL | swe.FLG_MOSEPH
    moon_output_tuple, _ = swe.calc_ut(julian_day_ut, swe.MOON, flags)
    moon_longitude = moon_output_tuple[0] % 360.0
    cusps, ascmc = swe.houses_ex(julian_day_ut, latitude, longitude, b"P", flags)
    ascendant_longitude = ascmc[0] % 360.0  # Ascendant is ascmc[0]

    natal_planets: Dict[str, float] = {}
    for planet_name, planet_id in PLANET_SWE_IDS.items():
        planet_output_tuple, _ = swe.calc_ut(julian_day_ut, planet_id, flags)
        lon_raw = planet_output_tuple[0]
        natal_planets[planet_name] = lon_raw % 360.0

    # Ketu is always 180 degrees opposite to Rahu
    if "Rahu" in natal_planets:
        natal_planets["Ketu"] = (natal_planets["Rahu"] + 180.0) % 360.0

    # House cusps are returned in cusps, which contains the 12 house cusps
    house_cusps = [cusps[i] % 360.0 for i in range(12)]

    return ComputedChart(
        moon_sign=_sign_from_longitude(moon_longitude),
        ascendant=_sign_from_longitude(ascendant_longitude),
        nakshatra=_nakshatra_from_longitude(moon_longitude),
        julian_day_ut=julian_day_ut,
        natal_planets=natal_planets,
        house_cusps=house_cusps,
    )


def _localized_birth_datetime(
    birth_date: date, birth_time: str, timezone_name: str
) -> datetime:
    hour_text, _, minute_text = birth_time.partition(":")
    hour = int(hour_text)
    minute = int(minute_text or "0")
    return datetime(
        birth_date.year,
        birth_date.month,
        birth_date.day,
        hour,
        minute,
        tzinfo=ZoneInfo(timezone_name),
    )


def _sign_from_longitude(longitude: float) -> str:
    index = int((longitude % 360.0) // 30.0)
    return SIDEREAL_ORDER[index]


def _nakshatra_from_longitude(longitude: float) -> str:
    index = int((longitude % 360.0) // NAKSHATRA_SPAN)
    return NAKSHATRA_NAMES[index]
