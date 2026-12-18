#!/usr/bin/env python3
"""Visible warning policy for continuous rolling-window compliance."""

from __future__ import annotations

from face_direction_log import (
    REQUIRED_DIRECTION_DWELL_SECONDS,
    TRACKED_DIRECTIONS,
)

SCAN_WARNING_TEXT = "SCAN THE POOL NOW"
LOOK_MORE_PREFIX = "Look more: "


def scan_warning_text(window_compliant: bool) -> str:
    """Warn whenever the latest rolling window is not compliant."""
    return "" if window_compliant else SCAN_WARNING_TEXT


def underwatched_directions(
    duration_totals: dict[str, float],
    *,
    required_dwell_seconds: float = REQUIRED_DIRECTION_DWELL_SECONDS,
) -> tuple[str, ...]:
    """Directions in the current 5s window with less than the required dwell."""
    return tuple(
        direction
        for direction in TRACKED_DIRECTIONS
        if duration_totals.get(direction, 0.0) + 1e-12 < required_dwell_seconds
    )


def look_more_text(
    window_compliant: bool,
    duration_totals: dict[str, float] | None = None,
    *,
    required_dwell_seconds: float = REQUIRED_DIRECTION_DWELL_SECONDS,
) -> str:
    """Short hint listing directions that still need ≥1s in the 5s window."""
    if window_compliant:
        return ""
    missing = underwatched_directions(
        duration_totals or {},
        required_dwell_seconds=required_dwell_seconds,
    )
    if not missing:
        return ""
    return LOOK_MORE_PREFIX + ", ".join(missing)
