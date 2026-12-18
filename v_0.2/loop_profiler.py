#!/usr/bin/env python3
"""Low-overhead aggregate profiling for the live monitoring loop."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

PROFILING_ENABLED = True
PROFILING_DURATION_SECONDS = 10.0

PROFILE_FRAME_CAPTURE = "frame_capture"
PROFILE_HEAD_ANALYSIS = "head_analysis"
PROFILE_WINDOW_AND_CSV = "window_and_csv"
PROFILE_PREVIEW_RENDER = "preview_render"
PROFILE_UI_AND_STATE = "ui_and_state"
PROFILE_TOTAL_LOOP = "total_loop"

PROFILING_STAGE_LABELS = (
    (PROFILE_FRAME_CAPTURE, "Frame capture"),
    (PROFILE_HEAD_ANALYSIS, "Head/MediaPipe analysis"),
    (PROFILE_WINDOW_AND_CSV, "Sliding window + CSV"),
    (PROFILE_PREVIEW_RENDER, "Preview conversion/render"),
    (PROFILE_UI_AND_STATE, "UI/state update"),
    (PROFILE_TOTAL_LOOP, "Total loop"),
)


class MonitoringLoopProfiler:
    """Accumulate stage totals/counts and print one terminal summary."""

    def __init__(
        self,
        *,
        enabled: bool = PROFILING_ENABLED,
        duration_seconds: float = PROFILING_DURATION_SECONDS,
        stage_labels: tuple[tuple[str, str], ...] = PROFILING_STAGE_LABELS,
        clock: Callable[[], float] = time.perf_counter,
        output: Callable[[str], None] = print,
    ) -> None:
        if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
            raise ValueError("Profiling duration must be positive and finite.")
        stage_names = [name for name, _label in stage_labels]
        if len(stage_names) != len(set(stage_names)):
            raise ValueError("Profiling stage names must be unique.")

        self.enabled = enabled
        self.duration_seconds = duration_seconds
        self.stage_labels = stage_labels
        self._clock = clock
        self._output = output
        self._started_at = clock()
        self._printed = False
        self._totals = {name: 0.0 for name in stage_names}
        self._counts = {name: 0 for name in stage_names}

    @property
    def printed(self) -> bool:
        return self._printed

    def should_collect(self) -> bool:
        return (
            self.enabled
            and not self._printed
            and self._clock() - self._started_at < self.duration_seconds
        )

    def record(self, stage: str, elapsed_seconds: float) -> None:
        """Add one measured sample without retaining per-frame values."""
        if not self.enabled or self._printed:
            return
        if stage not in self._totals:
            raise ValueError(f"Unknown profiling stage: {stage}")
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0.0:
            raise ValueError("Profile duration must be finite and nonnegative.")
        self._totals[stage] += elapsed_seconds
        self._counts[stage] += 1

    def finish_if_elapsed(self) -> bool:
        if (
            self.enabled
            and not self._printed
            and self._clock() - self._started_at >= self.duration_seconds
        ):
            return self.finish()
        return False

    def finish(self) -> bool:
        """Print the summary once; safe to call again or after an early stop."""
        if not self.enabled or self._printed:
            return False
        self._printed = True
        elapsed = self._clock() - self._started_at
        status = (
            "completed"
            if elapsed >= self.duration_seconds
            else f"stopped early after {elapsed:.2f} s"
        )
        lines = [
            "",
            (
                "Lifeguard live-loop profile "
                f"({status}; configured window {self.duration_seconds:.2f} s)"
            ),
            f"{'Stage':<28} {'Samples':>8} {'Average ms':>12}",
            "-" * 50,
        ]
        for stage, label in self.stage_labels:
            count = self._counts[stage]
            average_ms = (
                self._totals[stage] * 1000.0 / count if count else None
            )
            average_text = f"{average_ms:.3f}" if average_ms is not None else "—"
            lines.append(f"{label:<28} {count:>8} {average_text:>12}")

        total_count = self._counts.get(PROFILE_TOTAL_LOOP, 0)
        total_average = (
            self._totals[PROFILE_TOTAL_LOOP] / total_count
            if total_count
            else None
        )
        if total_average is None:
            lines.append("Total: no completed loop samples")
        else:
            throughput_fps = 1.0 / total_average if total_average > 0.0 else math.inf
            lines.append(
                f"Total average: {total_average * 1000.0:.3f} ms "
                f"({throughput_fps:.1f} FPS processing throughput)"
            )
        self._output("\n".join(lines))
        return True
