#!/usr/bin/env python3
"""Visible warning policy for continuous rolling-window compliance."""

from __future__ import annotations

SCAN_WARNING_TEXT = "SCAN THE POOL NOW"


def scan_warning_text(window_compliant: bool) -> str:
    """Warn whenever the latest rolling window is not compliant."""
    return "" if window_compliant else SCAN_WARNING_TEXT
