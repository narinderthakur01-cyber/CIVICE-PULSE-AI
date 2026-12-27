"""
Phase 3C: Transparent Rule-Based Priority Estimation for CivicPulse AI.

NYC 311 does not provide a ground-truth priority label column. Rather than
fabricating synthetic priority labels to train a classifier, CivicPulse AI
implements a transparent, configurable rule-based priority heuristic that
municipal administrators can review and override.
"""

from dataclasses import dataclass
from typing import List, Tuple

HIGH_PRIORITY_CATEGORIES = {
    "HEAT/HOT WATER",
    "WATER SYSTEM",
    "UNSANITARY CONDITION",
    "TRAFFIC SIGNAL CONDITION",
    "STREET LIGHT CONDITION",
    "ELECTRIC",
    "SAFETY",
    "GAS",
    "SEWER",
    "WATER LEAK",
}

MEDIUM_PRIORITY_CATEGORIES = {
    "PLUMBING",
    "PAINT/PLASTER",
    "DOOR/WINDOW",
    "STREET CONDITION",
    "NOISE - RESIDENTIAL",
    "NOISE - COMMERCIAL",
    "NOISE - STREET/SIDEWALK",
    "BLOCKED DRIVEWAY",
    "ENCAMPMENT",
    "GENERAL CONSTRUCTION/PLUMBING",
}

EMERGENCY_KEYWORDS = {
    "no heat",
    "no hot water",
    "leak",
    "flood",
    "flooding",
    "hazard",
    "exposed",
    "sparking",
    "outage",
    "broken",
    "collapse",
    "sewage",
    "fire",
    "gas",
    "blocked",
    "emergency",
    "urgent",
}


@dataclass
class PriorityAssessment:
    priority: str  # HIGH, MEDIUM, LOW
    score: int
    reasons: List[str]
    method: str = "Rule-Based Heuristic (Not ML; Admin Overridable)"


def estimate_priority(
    category: str,
    description: str = "",
    location_type: str = "",
) -> PriorityAssessment:
    """
    Compute a transparent rule-based priority level (HIGH, MEDIUM, LOW)
    from complaint category, description keywords, and premise context.
    """
    score = 0
    reasons: List[str] = []

    cat_upper = (category or "").strip().upper()
    desc_lower = (description or "").strip().lower()
    loc_lower = (location_type or "").strip().lower()

    if cat_upper in HIGH_PRIORITY_CATEGORIES:
        score += 3
        reasons.append(f"High-impact infrastructure/health category: {cat_upper}")
    elif cat_upper in MEDIUM_PRIORITY_CATEGORIES:
        score += 2
        reasons.append(f"Moderate urban service category: {cat_upper}")
    else:
        score += 1
        reasons.append(f"Standard municipal category: {cat_upper or 'Unspecified'}")

    matched_kw = [kw for kw in EMERGENCY_KEYWORDS if kw in desc_lower]
    if matched_kw:
        score += 2
        reasons.append(f"Urgency keywords detected: {', '.join(sorted(matched_kw)[:4])}")

    if any(k in loc_lower for k in ("hospital", "school", "senior", "subway", "highway")):
        score += 1
        reasons.append(f"Sensitive public location context: {location_type}")

    if score >= 4:
        priority = "HIGH"
    elif score >= 2:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    return PriorityAssessment(priority=priority, score=score, reasons=reasons)
