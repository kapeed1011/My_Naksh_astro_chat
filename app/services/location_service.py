from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple

try:
    from geopy.geocoders import Nominatim
except ImportError:  # pragma: no cover - exercised when dependency is unavailable
    Nominatim = None

try:
    from tzfpy import get_tz
except ImportError:  # pragma: no cover - exercised when dependency is unavailable
    get_tz = None


KNOWN_BIRTH_PLACES: Dict[str, Tuple[float, float, str]] = {
    "jaipur india": (26.9124, 75.7873, "Asia/Kolkata"),
    "jaipur, india": (26.9124, 75.7873, "Asia/Kolkata"),
    "new delhi india": (28.6139, 77.2090, "Asia/Kolkata"),
    "new delhi, india": (28.6139, 77.2090, "Asia/Kolkata"),
    "delhi india": (28.7041, 77.1025, "Asia/Kolkata"),
    "delhi, india": (28.7041, 77.1025, "Asia/Kolkata"),
    "mumbai india": (19.0760, 72.8777, "Asia/Kolkata"),
    "mumbai, india": (19.0760, 72.8777, "Asia/Kolkata"),
    "bengaluru india": (12.9716, 77.5946, "Asia/Kolkata"),
    "bengaluru, india": (12.9716, 77.5946, "Asia/Kolkata"),
    "bangalore india": (12.9716, 77.5946, "Asia/Kolkata"),
    "bangalore, india": (12.9716, 77.5946, "Asia/Kolkata"),
    "pune india": (18.5204, 73.8567, "Asia/Kolkata"),
    "pune, india": (18.5204, 73.8567, "Asia/Kolkata"),
    "chennai india": (13.0827, 80.2707, "Asia/Kolkata"),
    "chennai, india": (13.0827, 80.2707, "Asia/Kolkata"),
    "hyderabad india": (17.3850, 78.4867, "Asia/Kolkata"),
    "hyderabad, india": (17.3850, 78.4867, "Asia/Kolkata"),
    "kolkata india": (22.5726, 88.3639, "Asia/Kolkata"),
    "kolkata, india": (22.5726, 88.3639, "Asia/Kolkata"),
    "london uk": (51.5072, -0.1276, "Europe/London"),
    "london, uk": (51.5072, -0.1276, "Europe/London"),
    "london united kingdom": (51.5072, -0.1276, "Europe/London"),
    "london, united kingdom": (51.5072, -0.1276, "Europe/London"),
    "new york usa": (40.7128, -74.0060, "America/New_York"),
    "new york, usa": (40.7128, -74.0060, "America/New_York"),
    "new york, united states": (40.7128, -74.0060, "America/New_York"),
    "san francisco usa": (37.7749, -122.4194, "America/Los_Angeles"),
    "san francisco, usa": (37.7749, -122.4194, "America/Los_Angeles"),
    "los angeles usa": (34.0522, -118.2437, "America/Los_Angeles"),
    "los angeles, usa": (34.0522, -118.2437, "America/Los_Angeles"),
    "toronto canada": (43.6532, -79.3832, "America/Toronto"),
    "toronto, canada": (43.6532, -79.3832, "America/Toronto"),
    "dubai uae": (25.2048, 55.2708, "Asia/Dubai"),
    "dubai, uae": (25.2048, 55.2708, "Asia/Dubai"),
    "singapore": (1.3521, 103.8198, "Asia/Singapore"),
}


@dataclass
class ResolvedBirthLocation:
    place_name: str
    latitude: float
    longitude: float
    timezone_name: str
    source: str


def normalize_place_query(place_name: str) -> str:
    return " ".join(place_name.strip().lower().replace(",", " , ").split()).replace(" ,", ",")


@lru_cache(maxsize=128)
def resolve_birth_location(place_name: str) -> Optional[ResolvedBirthLocation]:
    normalized = normalize_place_query(place_name)
    if normalized in KNOWN_BIRTH_PLACES:
        latitude, longitude, timezone_name = KNOWN_BIRTH_PLACES[normalized]
        return ResolvedBirthLocation(
            place_name=place_name,
            latitude=latitude,
            longitude=longitude,
            timezone_name=timezone_name,
            source="known-place-registry",
        )

    if Nominatim is None:
        return None

    try:
        geolocator = Nominatim(user_agent="mynaksh-birth-location")
        result = geolocator.geocode(place_name, timeout=8)
    except Exception:
        return None

    if result is None:
        return None

    timezone_name = _timezone_for_coordinates(result.longitude, result.latitude)
    if timezone_name is None:
        return None

    return ResolvedBirthLocation(
        place_name=result.address or place_name,
        latitude=float(result.latitude),
        longitude=float(result.longitude),
        timezone_name=timezone_name,
        source="geocoded",
    )


def _timezone_for_coordinates(longitude: float, latitude: float) -> Optional[str]:
    if get_tz is None:
        return None
    try:
        timezone_name = get_tz(longitude, latitude)
    except Exception:
        return None
    return timezone_name or None
