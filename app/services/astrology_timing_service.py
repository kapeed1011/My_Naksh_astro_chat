from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import swisseph as swe

from app.services.chart_service import ComputedChart, PLANET_SWE_IDS, SIDEREAL_ORDER
from app.services.profile_service import DerivedProfile


TIMING_CUES = (
    "when",
    "timing",
    "date",
    "month",
    "year",
    "kab",
    "कब",
)
MARRIAGE_KEYWORDS = ("marry", "marriage", "married", "wedding", "shaadi", "शादी", "विवाह")
LOVE_KEYWORDS = ("love", "partner", "relationship", "romance", "partner", "प्रेम", "रिश्ता")
CAREER_KEYWORDS = ("career", "job", "work", "promotion", "profession", "करियर", "नौकरी", "काम")
MONTH_FORMAT = "%B %Y"

# Astrological weights for transit scoring
ASPECT_WEIGHTS = {
    "conjunction": 1.2,
    "opposition": 0.8,
    "trine": 1.0,
    "square": 0.6,
    "house_transit": 0.5, # Generic weight, can be refined by specific house
}

# Planet significance by domain (higher value = more significant)
PLANET_DOMAIN_WEIGHTS = {
    "marriage": {"Venus": 1.5, "Jupiter": 1.3, "Moon": 1.0, "Saturn": 0.7},
    "love": {"Venus": 1.5, "Moon": 1.2, "Jupiter": 1.0, "Mars": 0.8},
    "career": {"Mars": 1.3, "Jupiter": 1.2, "Saturn": 1.0, "Sun": 0.9, "Mercury": 0.8},
    "general": {"Jupiter": 1.0, "Sun": 0.8, "Moon": 0.7},
}

# House significance by domain (higher value = more significant for a transit into this house)
# Based on traditional astrological interpretations
HOUSE_DOMAIN_WEIGHTS = {
    "marriage": {7: 1.8, 1: 1.2, 5: 1.0, 8: 0.7, 11: 0.8},
    "love": {5: 1.8, 7: 1.5, 1: 1.0, 11: 0.9},
    "career": {10: 1.8, 6: 1.5, 2: 1.2, 1: 1.0, 11: 0.9},
    "general": {1: 1.0, 10: 0.9, 5: 0.8, 9: 0.7},
}

# Orbs for aspects (degrees)
ORB_DEFAULT = 3.0 # Default orb for minor aspects and general influence
ORB_STRENGTHS = {
    "conjunction": 6.0,
    "opposition": 5.0,
    "trine": 4.0,
    "square": 4.0,
    "house_transit": 3.0, # Orb for a planet to be considered "in" a house cusp
}


@dataclass
class TransitAspect:
    planet: str
    aspect_type: str  # e.g., 'conjunction', 'opposition', 'trine'
    transit_date: date = field(compare=False) # Date of the transit
    natal_planet: str | None = None  # Natal planet it's aspecting
    natal_house: int | None = None  # Natal house it's transiting
    strength: float = 0.0
    description_en: str = ""
    description_hi: str = ""


@dataclass
class TimingInsight:
    is_timing_question: bool
    domain: str = "general"
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    summary_en: str = ""
    summary_hi: str = ""
    basis_signals_en: List[str] = field(default_factory=list)
    basis_signals_hi: List[str] = field(default_factory=list)
    transit_aspects: List[TransitAspect] = field(default_factory=list)
    caution_en: str = (
        "Treat this as a soft astrological window rather than an exact guarantee."
    )
    caution_hi: str = "इसे सटीक भविष्यवाणी नहीं, बल्कि एक संभावित ज्योतिषीय समय-खिड़की समझें।"


def build_timing_insight(message: str, profile: DerivedProfile, natal_chart: Optional[ComputedChart]) -> TimingInsight:
    lowered = message.lower()
    if not _is_timing_question(lowered):
        return TimingInsight(is_timing_question=False)

    domain = _detect_domain(lowered)

    if natal_chart:
        return _compute_transit_based_insight(domain, natal_chart, profile)
    else:
        # Fallback to previous heuristic logic if no natal chart
        start_offset, duration_months = _derive_heuristic_window_offsets(profile, domain)
        start_date = _shift_months(datetime.utcnow().date().replace(day=1), start_offset)
        end_date = _shift_months(start_date, duration_months - 1)
        window_start = start_date.strftime(MONTH_FORMAT)
        window_end = end_date.strftime(MONTH_FORMAT)
        basis_en, basis_hi = _build_heuristic_basis_signals(profile, domain)

        return TimingInsight(
            is_timing_question=True,
            domain=domain,
            window_start=window_start,
            window_end=window_end,
            summary_en=_summary_en(domain, window_start, window_end),
            summary_hi=_summary_hi(domain, window_start, window_end),
            basis_signals_en=basis_en,
            basis_signals_hi=basis_hi,
        )


def _compute_transit_based_insight(domain: str, natal_chart: ComputedChart, profile: DerivedProfile) -> TimingInsight:
    current_date = datetime.utcnow().date()
    forecast_months = 6  # Forecast for the next 6 months

    transit_aspects: List[TransitAspect] = []
    # To store scores for each month and domain, helping to identify the most potent timing window
    monthly_scores: Dict[Tuple[int, int], float] = {} # Key: (year, month), Value: score
    
    basis_en: List[str] = []
    basis_hi: List[str] = []

    for month_offset in range(forecast_months):
        transit_date = _shift_months(current_date, month_offset)
        jd_transit = swe.julday(transit_date.year, transit_date.month, transit_date.day, 0.0) # Midnight UT
        flags = swe.FLG_SIDEREAL | swe.FLG_MOSEPH

        for planet_name, planet_id in PLANET_SWE_IDS.items():
            # Calculate transit planet position
            transit_output_tuple, _ = swe.calc_ut(jd_transit, planet_id, flags)
            transit_lon = transit_output_tuple[0]
            transit_lon %= 360.0

            # Aspects to natal planets
            for natal_planet_name, natal_lon in natal_chart.natal_planets.items():
                aspect = _calculate_aspect(transit_lon, natal_lon)
                if aspect:
                    score = (
                        aspect.strength
                        * ASPECT_WEIGHTS.get(aspect.aspect_type, 0.5)
                        * PLANET_DOMAIN_WEIGHTS.get(domain, {}).get(planet_name, 1.0)
                        * PLANET_DOMAIN_WEIGHTS.get(domain, {}).get(natal_planet_name, 1.0)
                    )
                    transit_aspects.append(
                        TransitAspect(
                            planet=planet_name,
                            aspect_type=aspect.aspect_type,
                            transit_date=transit_date, # Added transit_date
                            natal_planet=natal_planet_name,
                            strength=score, # Store the computed score as strength
                            description_en=f"{planet_name} transiting {aspect.aspect_type} {natal_planet_name}",
                            description_hi=f"{planet_name} का {natal_planet_name} पर {aspect.aspect_type} गोचर",
                        )
                    )
                    # Accumulate score for the current month
                    month_key = (transit_date.year, transit_date.month)
                    monthly_scores[month_key] = monthly_scores.get(month_key, 0.0) + score
            
            # Transits through natal houses (simplified - just check which house cusp it crossed)
            # We use a placeholder for prev_transit_lon here for simplicity in scoring, as the exact 
            # ingress/egress is more complex to calculate for a simple scoring model.
            for i, cusp_lon in enumerate(natal_chart.house_cusps):
                # Simplified check: if transit_lon is within a certain orb of a cusp
                # This is a very basic check for proximity to a house cusp.
                # Real transit analysis is complex and would involve ingress/egress and orb considerations.
                # For now, if the planet is simply in the house, we add a score.
                # A more accurate check would involve `swe.houses_ex` for the *transit* date.
                
                # Determine the house the transit planet is currently in
                # Find which house cusp longitude the transit_lon is between
                house_idx = -1
                for j in range(12):
                    start_cusp = natal_chart.house_cusps[j]
                    end_cusp = natal_chart.house_cusps[(j + 1) % 12]

                    # Handle 0/360 boundary for houses
                    if start_cusp > end_cusp:
                        if transit_lon >= start_cusp or transit_lon < end_cusp:
                            house_idx = j
                            break
                    else:
                        if start_cusp <= transit_lon < end_cusp:
                            house_idx = j
                            break
                
                if house_idx != -1:
                    house_number = house_idx + 1 # House numbers are 1-based
                    score = (
                        ASPECT_WEIGHTS.get("house_transit", 0.5)
                        * PLANET_DOMAIN_WEIGHTS.get(domain, {}).get(planet_name, 1.0)
                        * HOUSE_DOMAIN_WEIGHTS.get(domain, {}).get(house_number, 1.0)
                    )
                    # Only add a house transit aspect if it's significant
                    if score > 0.1: # Add a threshold to filter less important house transits
                        transit_aspects.append(
                            TransitAspect(
                                planet=planet_name,
                                aspect_type="house_transit",
                                transit_date=transit_date, # Added transit_date
                                natal_house=house_number,
                                strength=score, # Store the computed score as strength
                                description_en=f"{planet_name} transiting through natal house {house_number}",
                                description_hi=f"{planet_name} natal house {house_number} में गोचर कर रहा है",
                            )
                        )
                        # Accumulate score for the current month
                        month_key = (transit_date.year, transit_date.month)
                        monthly_scores[month_key] = monthly_scores.get(month_key, 0.0) + score
    # Determine the strongest month(s) based on accumulated scores
    if monthly_scores:
        max_score = 0.0
        strongest_months: List[Tuple[int, int]] = []
        for month_key, score in monthly_scores.items():
            if score > max_score:
                max_score = score
                strongest_months = [month_key]
            elif score == max_score:
                strongest_months.append(month_key)
        
        # Sort chronologically to get the earliest strongest month for window_start
        strongest_months.sort()

        if strongest_months:
            # For simplicity, if multiple months have max score, we pick the first one for the start
            # and potentially the last one if they form a contiguous block.
            # For now, let's just use the first strongest month as the core of our window.
            first_strongest_year, first_strongest_month = strongest_months[0]
            window_start_date = date(first_strongest_year, first_strongest_month, 1)
            window_start = window_start_date.strftime(MONTH_FORMAT)
            
            # For now, keep the window as a 3-month period around the strongest month.
            # This can be made more sophisticated to detect contiguous blocks of high scores.
            window_end_date = _shift_months(window_start_date, 2) # 3-month window: current month + 2 more
            window_end = window_end_date.strftime(MONTH_FORMAT)
        else:
            # Fallback to current date + forecast if no strong months detected (shouldn't happen with scores > 0)
            window_start = current_date.strftime(MONTH_FORMAT)
            window_end = _shift_months(current_date, forecast_months - 1).strftime(MONTH_FORMAT)
    else:
        # Fallback if no scores accumulated (e.g., no aspects found)
        window_start = current_date.strftime(MONTH_FORMAT)
        window_end = _shift_months(current_date, forecast_months - 1).strftime(MONTH_FORMAT)

    # Filter and summarize transit aspects based on domain
    _filter_and_summarize_transits(domain, transit_aspects, basis_en, basis_hi, profile, window_start_date, window_end_date)

    return TimingInsight(
        is_timing_question=True,
        domain=domain,
        window_start=window_start,
        window_end=window_end,
        summary_en=_summary_en(domain, window_start, window_end),
        summary_hi=_summary_hi(domain, window_start, window_end),
        basis_signals_en=basis_en,
        basis_signals_hi=basis_hi,
        transit_aspects=transit_aspects,
    )


@dataclass
class _AspectResult:
    aspect_type: str
    strength: float

def _calculate_aspect(lon1: float, lon2: float) -> Optional[_AspectResult]:
    diff = abs(lon1 - lon2) % 360.0
    if diff > 180:
        diff = 360 - diff

    aspect_info = [
        ("conjunction", 0, ORB_STRENGTHS["conjunction"], 1.0),
        ("opposition", 180, ORB_STRENGTHS["opposition"], 0.8),
        ("trine", 120, ORB_STRENGTHS["trine"], 0.7),
        ("square", 90, ORB_STRENGTHS["square"], 0.6),
    ]

    for aspect_type, angle, orb, base_strength in aspect_info:
        if abs(diff - angle) < orb:
            strength = base_strength * (1 - (abs(diff - angle) / orb)) # Stronger closer to exact
            return _AspectResult(aspect_type, strength)
    return None

def _is_crossing_cusp(transit_lon: float, prev_transit_lon: float, cusp_lon: float) -> bool:
    # Define an orb for house transits
    cusp_orb = ORB_STRENGTHS["house_transit"]

    # Check if the transit planet is within the orb of the cusp
    # This needs to handle the 0/360 degree boundary
    diff_to_cusp = abs(transit_lon - cusp_lon) % 360.0
    if diff_to_cusp > 180:
        diff_to_cusp = 360 - diff_to_cusp
    
    return diff_to_cusp < cusp_orb

def _filter_and_summarize_transits(domain: str, transit_aspects: List[TransitAspect], basis_en: List[str], basis_hi: List[str], profile: DerivedProfile, window_start_date: date, window_end_date: date):
    # Filter and summarize transit aspects based on domain and within the determined window
    relevant_transits = [
        ta for ta in transit_aspects 
        if window_start_date <= _get_transit_date(ta, profile) <= window_end_date # Assuming TransitAspect can give its date
    ]

    # Sort and pick top 2 relevant transits for basis signals
    for aspect in sorted(relevant_transits, key=lambda x: x.strength, reverse=True)[:2]:
        basis_en.append(aspect.description_en)
        basis_hi.append(aspect.description_hi)

    # Add general domain-specific phrases, now more relevant since we have a focused window
    if domain == "marriage":
        basis_en.insert(0, "Key transits to Venus, Jupiter, and 7th house are considered for marriage timing, especially within this potent window.")
        basis_hi.insert(0, "विवाह के समय के लिए शुक्र, बृहस्पति और 7वें भाव के प्रमुख गोचरों पर विचार किया जाता है, खासकर इस शक्तिशाली समय-खिड़की के भीतर।")
    elif domain == "career":
        basis_en.insert(0, "Mars, Saturn, and 10th house transits are important for career opportunities, amplified during this period.")
        basis_hi.insert(0, "करियर के अवसरों के लिए मंगल, शनि और 10वें भाव के गोचर महत्वपूर्ण हैं, इस अवधि के दौरान वे प्रबल होते हैं।")
    elif domain == "love":
        basis_en.insert(0, "Transits to Venus, Moon, and 5th/7th houses influence love and relationships, with heightened activity in this window.")
        basis_hi.insert(0, "शुक्र, चंद्रमा और 5वें/7वें भाव के गोचर प्रेम और रिश्तों को प्रभावित करते हैं, इस समय-खिड़की में गतिविधि बढ़ जाती है।")

    # Add profile basis signals as before
    moon_name = profile.moon_sign or "Moon"
    asc_name = profile.ascendant or "Ascendant"
    nakshatra_name = _nakshatra_name(profile.nakshatra)
    moon_label_en = "computed moon-sign" if profile.chart_source == "computed" else "moon-sign fallback"
    asc_label_en = "computed ascendant" if profile.chart_source == "computed" else "ascendant fallback"
    nakshatra_label_en = "computed nakshatra" if profile.chart_source == "computed" else "nakshatra fallback"
    moon_label_hi = "computed moon sign" if profile.chart_source == "computed" else "moon sign fallback"
    asc_label_hi = "computed ascendant" if profile.chart_source == "computed" else "ascendant fallback"
    nakshatra_label_hi = "computed nakshatra" if profile.chart_source == "computed" else "nakshatra fallback"

    basis_en.extend([
        f"{profile.zodiac} sun themes shape the overall timing rhythm.",
        f"{moon_name} {moon_label_en} themes influence emotional readiness and receptivity.",
        f"{asc_name} {asc_label_en} themes influence outer decisions and momentum.",
        f"{nakshatra_name} {nakshatra_label_en} themes describe the tone of the upcoming phase.",
    ])
    basis_hi.extend([
        f"{profile.zodiac} सूर्य-राशि की थीम इस समय-चक्र की मुख्य दिशा देती है।",
        f"{moon_name} {moon_label_hi} आपकी भावनात्मक तैयारी और ग्रहणशीलता को प्रभावित करती है।",
        f"{asc_name} {asc_label_hi} बाहरी निर्णयों और गति को प्रभावित करती है।",
        f"{nakshatra_name} {nakshatra_label_hi} आने वाले चरण की प्रकृति को दर्शाती है।",
    ])

def _get_transit_date(aspect: TransitAspect, profile: DerivedProfile) -> date:
    return aspect.transit_date

def _is_timing_question(message: str) -> bool:
    return any(cue in message for cue in TIMING_CUES)


def _detect_domain(message: str) -> str:
    if any(keyword in message for keyword in MARRIAGE_KEYWORDS):
        return "marriage"
    if any(keyword in message for keyword in CAREER_KEYWORDS):
        return "career"
    if any(keyword in message for keyword in LOVE_KEYWORDS):
        return "love"
    return "general"


def _derive_heuristic_window_offsets(profile: DerivedProfile, domain: str) -> Tuple[int, int]:
    zodiac_index = _sign_index(profile.zodiac)
    moon_index = _sign_index(profile.moon_sign)
    asc_index = _sign_index(profile.ascendant)
    nakshatra_weight = sum(ord(char) for char in _nakshatra_name(profile.nakshatra)) % 6
    domain_offset = {"marriage": 5, "career": 2, "love": 3, "general": 4}[domain]
    domain_duration = {"marriage": 6, "career": 4, "love": 5, "general": 4}[domain]

    start_offset = 1 + ((zodiac_index * 2 + moon_index + asc_index + nakshatra_weight + domain_offset) % 9)
    duration = domain_duration + ((moon_index + nakshatra_weight) % 3)
    return start_offset, duration


def _build_heuristic_basis_signals(profile: DerivedProfile, domain: str) -> tuple[List[str], List[str]]:
    moon_name = profile.moon_sign or "Moon"
    asc_name = profile.ascendant or "Ascendant"
    nakshatra_name = _nakshatra_name(profile.nakshatra)
    moon_label_en = "computed moon-sign" if profile.chart_source == "computed" else "moon-sign fallback"
    asc_label_en = "computed ascendant" if profile.chart_source == "computed" else "ascendant fallback"
    nakshatra_label_en = "computed nakshatra" if profile.chart_source == "computed" else "nakshatra fallback"
    moon_label_hi = "computed moon sign" if profile.chart_source == "computed" else "moon sign fallback"
    asc_label_hi = "computed ascendant" if profile.chart_source == "computed" else "ascendant fallback"
    nakshatra_label_hi = "computed nakshatra" if profile.chart_source == "computed" else "nakshatra fallback"

    en = [
        f"{profile.zodiac} sun themes shape the overall timing rhythm.",
        f"{moon_name} {moon_label_en} themes influence emotional readiness and receptivity.",
        f"{asc_name} {asc_label_en} themes influence outer decisions and momentum.",
        f"{nakshatra_name} {nakshatra_label_en} themes describe the tone of the upcoming phase.",
    ]
    hi = [
        f"{profile.zodiac} सूर्य-राशि की थीम इस समय-चक्र की मुख्य दिशा देती है।",
        f"{moon_name} {moon_label_hi} आपकी भावनात्मक तैयारी और ग्रहणशीलता को प्रभावित करती है।",
        f"{asc_name} {asc_label_hi} बाहरी निर्णयों और गति को प्रभावित करती है।",
        f"{nakshatra_name} {nakshatra_label_hi} आने वाले चरण की प्रकृति को दर्शाती है।",
    ]

    if domain == "marriage":
        en.insert(0, "Relationship timing is weighted toward commitment, partnership readiness, and emotional stability.")
        hi.insert(0, "विवाह-समय का संकेत प्रतिबद्धता, साझेदारी की तैयारी और भावनात्मक स्थिरता पर आधारित है।")
    elif domain == "career":
        en.insert(0, "Career timing is weighted toward opportunity, visibility, and disciplined action.")
        hi.insert(0, "करियर-समय का संकेत अवसर, पहचान और अनुशासित प्रयास पर आधारित है।")
    elif domain == "love":
        en.insert(0, "Relationship timing is weighted toward emotional openness, attraction, and communication.")
        hi.insert(0, "रिश्ते के समय का संकेत भावनात्मक खुलापन, आकर्षण और संवाद पर आधारित है।")

    return en, hi


def _summary_en(domain: str, window_start: str, window_end: str) -> str:
    if domain == "marriage":
        return f"A soft marriage timing window looks strongest between {window_start} and {window_end}."
    if domain == "career":
        return f"A soft career timing window looks strongest between {window_start} and {window_end}."
    if domain == "love":
        return f"A soft relationship timing window looks strongest between {window_start} and {window_end}."
    return f"A soft timing window looks strongest between {window_start} and {window_end}."


def _summary_hi(domain: str, window_start: str, window_end: str) -> str:
    if domain == "marriage":
        return f"विवाह के लिए एक संभावित समय-खिड़की {window_start} से {window_end} के बीच अधिक मजबूत दिखती है।"
    if domain == "career":
        return f"करियर के लिए एक संभावित समय-खिड़की {window_start} से {window_end} के बीच अधिक मजबूत दिखती है।"
    if domain == "love":
        return f"रिश्ते के लिए एक संभावित समय-खिड़की {window_start} से {window_end} के बीच अधिक मजबूत दिखती है।"
    return f"एक संभावित समय-खिड़की {window_start} से {window_end} के बीच अधिक मजबूत दिखती है।"


def _sign_index(sign: Optional[str]) -> int:
    if not sign:
        return 0
    clean_sign = sign.split("(", 1)[0].strip()
    return SIDEREAL_ORDER.index(clean_sign) if clean_sign in SIDEREAL_ORDER else 0


def _nakshatra_name(nakshatra: Optional[str]) -> str:
    if not nakshatra:
        return "Nakshatra"
    return nakshatra.split("(", 1)[0].strip()


def _shift_months(base: date, months: int) -> date:
    month_index = base.month - 1 + months
    year = base.year + month_index // 12
    month = (month_index % 12) + 1
    return date(year, month, 1)
