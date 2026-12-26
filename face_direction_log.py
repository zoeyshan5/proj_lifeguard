#!/usr/bin/env python3
"""Incremental rolling direction window and batched CSV logging."""

from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

WINDOW_DURATION_SECONDS = 15.0
REQUIRED_DIRECTION_DWELL_SECONDS = 1.0
CSV_FLUSH_INTERVAL_SECONDS = 1.0
FACE_DIRECTION_LOG_PATH = ROOT / "face_dir_log.csv"

TRACKED_DIRECTIONS = ("LEFT", "CENTER", "RIGHT")
NO_FACE_DIRECTION = "NO FACE"
CSV_HEADER = ("timestamp_seconds", "direction")


@dataclass(frozen=True)
class DirectionInterval:
    """One closed time interval attributed to a direction."""

    start: float
    end: float
    direction: str

    @property
    def duration(self) -> float:
        return self.end - self.start


class FaceDirectionLog:
    """Own the CSV and an O(1)-amortized rolling dwell-time window.

    Every sample closes the preceding direction interval. New intervals are
    added once, and expired intervals are removed once; window updates never
    rescan all samples.

    NO FACE is logged to the CSV as a hole: it does not add LEFT/CENTER/RIGHT
    dwell and does not advance the window clock, so existing counters stay
    put until a face is seen again. The window covers the most recent
    ``window_duration_seconds`` of face-present time, stretched across any
    holes.
    """

    def __init__(
        self,
        *,
        log_path: Path = FACE_DIRECTION_LOG_PATH,
        window_duration_seconds: float = WINDOW_DURATION_SECONDS,
        required_dwell_seconds: float = REQUIRED_DIRECTION_DWELL_SECONDS,
        flush_interval_seconds: float = CSV_FLUSH_INTERVAL_SECONDS,
        reset_csv: bool = True,
    ) -> None:
        values = (
            window_duration_seconds,
            required_dwell_seconds,
            flush_interval_seconds,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("Window, dwell, and flush durations must be positive.")
        if required_dwell_seconds * len(TRACKED_DIRECTIONS) > window_duration_seconds:
            raise ValueError("Required direction dwell cannot fit inside the window.")

        self.log_path = Path(log_path)
        self.window_duration_seconds = window_duration_seconds
        self.required_dwell_seconds = required_dwell_seconds
        self.flush_interval_seconds = flush_interval_seconds
        self._intervals: deque[DirectionInterval] = deque()
        self._totals = {direction: 0.0 for direction in TRACKED_DIRECTIONS}
        self._pending_rows: list[tuple[float, str]] = []
        self._last_timestamp: float | None = None
        self._last_direction = NO_FACE_DIRECTION
        self._last_flush_timestamp: float | None = None
        self._face_clock = 0.0
        self._window_compliant = False

        if reset_csv:
            self._reset_csv()
        elif not self.log_path.exists():
            self._reset_csv()

    @property
    def duration_totals(self) -> dict[str, float]:
        return self._totals.copy()

    @property
    def pending_sample_count(self) -> int:
        return len(self._pending_rows)

    @property
    def interval_count(self) -> int:
        return len(self._intervals)

    @property
    def window_compliant(self) -> bool:
        return self._window_compliant

    def _reset_csv(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(CSV_HEADER)

    @staticmethod
    def _normalize_direction(direction: str) -> str:
        normalized = direction.strip().upper()
        if normalized not in TRACKED_DIRECTIONS and normalized != "NO FACE":
            raise ValueError(
                "Direction must be LEFT, CENTER, RIGHT, or NO FACE."
            )
        return normalized

    def reset_window(self) -> None:
        """Start a fresh scan window without truncating the session CSV."""
        self._intervals.clear()
        for direction in TRACKED_DIRECTIONS:
            self._totals[direction] = 0.0
        self._last_timestamp = None
        self._last_direction = NO_FACE_DIRECTION
        self._face_clock = 0.0
        self._window_compliant = False

    def record(self, timestamp_seconds: float, direction: str) -> bool:
        """Record one processed frame and return current window compliance."""
        if not math.isfinite(timestamp_seconds):
            raise ValueError("Timestamp must be finite.")
        normalized = self._normalize_direction(direction)
        if (
            self._last_timestamp is not None
            and timestamp_seconds < self._last_timestamp
        ):
            raise ValueError("Timestamps must be nondecreasing.")

        self._pending_rows.append((timestamp_seconds, normalized))
        if self._last_flush_timestamp is None:
            self._last_flush_timestamp = timestamp_seconds

        if (
            self._last_timestamp is not None
            and timestamp_seconds > self._last_timestamp
            and self._last_direction in TRACKED_DIRECTIONS
            and normalized in TRACKED_DIRECTIONS
        ):
            # Face-to-face only. NO FACE is a hole: do not bill the gap to
            # the previous direction and do not advance the window clock.
            duration = timestamp_seconds - self._last_timestamp # timestamp_seconds diverge if no face is hole
            start_face = self._face_clock  # start time of interval
            self._face_clock += duration  # end time of interval
            interval = DirectionInterval( # creaates interval object
                start_face,
                self._face_clock,
                self._last_direction,
            )
            self._intervals.append(interval)
            self._totals[self._last_direction] += duration # adds to dict tracking each direction

        self._last_timestamp = timestamp_seconds
        self._last_direction = normalized
        # Expire in face-present time so NO FACE holes do not age dwell out.
        self._expire(self._face_clock - self.window_duration_seconds)

        complete = all(
            self._totals[direction] + 1e-12 >= self.required_dwell_seconds
            for direction in TRACKED_DIRECTIONS
        )
        self._window_compliant = complete

        if (
            timestamp_seconds - self._last_flush_timestamp
            >= self.flush_interval_seconds
        ):
            self.flush()
            self._last_flush_timestamp = timestamp_seconds
        return complete

    def _expire(self, cutoff: float) -> None:
        while self._intervals and self._intervals[0].end <= cutoff: # while intervals not empty and exceed window
            expired = self._intervals.popleft() # remove from intervals
            self._totals[expired.direction] -= expired.duration # remove from total direction count

        if self._intervals and self._intervals[0].start < cutoff: # if interval straddles cutoff, subtracts part of interval
            interval = self._intervals[0]
            removed_duration = cutoff - interval.start
            self._totals[interval.direction] -= removed_duration
            self._intervals[0] = DirectionInterval(
                cutoff,
                interval.end,
                interval.direction,
            )

        for direction in TRACKED_DIRECTIONS:
            if abs(self._totals[direction]) < 1e-12:
                self._totals[direction] = 0.0

    def flush(self) -> None:
        """Append all currently buffered samples in one CSV write."""
        if not self._pending_rows:
            return
        with self.log_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerows(
                (f"{timestamp:.6f}", direction)
                for timestamp, direction in self._pending_rows
            )
        self._pending_rows.clear()

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> "FaceDirectionLog":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
