"""Single source of truth for document v3.0 CCS scoring rules."""

from __future__ import annotations

import math


OPACITY_NAMES = ("opacity_0", "opacity_1", "opacity_2", "opacity_3")
AREA_STRATUM_NAMES = ("area_gt20", "area_16_to_20", "area_le16")
CCS_NAMES = ("negative", "mild_positive", "severe_positive")


def area_stratum(area_mm2: float) -> int:
    """Return 0 for A>20, 1 for 16<A<=20, or 2 for A<=16 mm²."""
    area = float(area_mm2)
    if not math.isfinite(area) or area < 0:
        raise ValueError("opening area must be finite and non-negative")
    return 0 if area > 20.0 else 1 if area > 16.0 else 2


def final_ccs(opacity_grade: int, area_mm2: float) -> int:
    """Return 0 negative, 1 mild positive, or 2 severe positive."""
    grade = int(opacity_grade)
    if grade not in range(4):
        raise ValueError("opacity grade must be 0, 1, 2, or 3")
    if grade != 3:
        area_stratum(area_mm2)  # Validate the independently required area output.
        return 0
    return area_stratum(area_mm2)


def ccs_positive(opacity_grade: int, area_mm2: float) -> int:
    """Collapse mild and severe CCS-positive outcomes."""
    return int(final_ccs(opacity_grade, area_mm2) > 0)
