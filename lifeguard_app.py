#!/usr/bin/env python3
"""Six-screen desktop app that reminds a lifeguard to scan the pool."""

from __future__ import annotations

import argparse
import math
import subprocess
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import messagebox, ttk
from typing import Callable

try:
    import cv2
    import mediapipe as mp
    from PIL import Image, ImageTk
except ImportError as exc:
    cv2 = None
    mp = None
    Image = None
    ImageTk = None
    APP_VISION_IMPORT_ERROR = exc
else:
    APP_VISION_IMPORT_ERROR = None

from head_direction import (
    DETECTOR_PATH,
    DETECTOR_URL,
    LANDMARKER_PATH,
    LANDMARKER_URL,
    HeadDirectionEstimator,
    average_yaw_samples,
    boundary_angles_from_distances,
    detect_head,
    ensure_model,
    in_calibration_sample_window,
    map_direction_for_user,
)
from face_direction_log import (
    CSV_FLUSH_INTERVAL_SECONDS,
    FACE_DIRECTION_LOG_PATH,
    REQUIRED_DIRECTION_DWELL_SECONDS,
    WINDOW_DURATION_SECONDS,
    FaceDirectionLog,
)
from loop_profiler import (
    PROFILE_FRAME_CAPTURE,
    PROFILE_HEAD_ANALYSIS,
    PROFILE_PREVIEW_RENDER,
    PROFILE_TOTAL_LOOP,
    PROFILE_UI_AND_STATE,
    PROFILE_WINDOW_AND_CSV,
    MonitoringLoopProfiler,
)
from scan_reminder import look_more_text, scan_warning_text

CALIBRATION_SECONDS = 5
CALIBRATION_WARMUP_SECONDS = 1.0
MAX_CALIBRATION_HEAD_ANGLE_DEGREES = 40.0
CALIBRATION_ANGLE_WARNING_TEXT = (
    "CAMERA ANGLE IS TOO FAR OFF\n"
    "Face detection may be unreliable. Reposition the camera if possible."
)
MAX_CENTER_ANGLE_DEGREES = 15.0
MIRROR_PREVIEW = True
PREVIEW_FPS = 20.0
PROCESSING_FPS: float | None = 10.0
PREVIEW_INTERVAL_MS = round(1000.0 / PREVIEW_FPS)
PROCESSING_INTERVAL_SECONDS = (
    0.0 if PROCESSING_FPS is None else 1.0 / PROCESSING_FPS
)
HEAD_DIRECTION_SMOOTHING_FRAMES = 5
FACE_DIRECTION_LOG_FILE = FACE_DIRECTION_LOG_PATH
POOL_WATER_IMAGE = Path(__file__).resolve().parent / "pool_water.png"
PREVIEW_WIDTH = 560
PREVIEW_HEIGHT = 420
SIDE_PANEL_WIDTH = 320
SIDE_PANEL_WRAPLENGTH = 272


DIRECTION_ALERT_NAMES = {
    "left": "left",
    "right": "right",
    "center": "center",
    "no face": "no_face",
}


def play_alert(name: str) -> subprocess.Popen | None:
    """Play a named wav from the app's sounds/ folder without blocking the UI."""
    path = Path(__file__).resolve().parent / "sounds" / f"{name}.wav"
    if not path.is_file():
        return None
    return subprocess.Popen(["afplay", str(path)])


def direction_alert_name(direction: str) -> str:
    """Map a displayed or classified direction label to a sounds/ wav stem."""
    return DIRECTION_ALERT_NAMES[direction.strip().lower()]


def prepare_preview_frame(frame_bgr, *, mirror: bool = MIRROR_PREVIEW):
    """Return display pixels without modifying the analyzed camera frame."""
    return cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()


def preview_photoimage(image):
    """Fit a frame inside the fixed preview canvas without changing canvas size."""
    fitted = image.copy()
    fitted.thumbnail((PREVIEW_WIDTH, PREVIEW_HEIGHT), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(fitted)


def classify_direction_sample(
    raw_yaw: float | None,
    estimator: HeadDirectionEstimator,
    *,
    mirror_preview: bool = MIRROR_PREVIEW,
) -> tuple[float | None, str]:
    """Classify raw analysis, then map the label to the user's preview."""
    yaw, raw_direction = estimator.update(raw_yaw)
    return yaw, map_direction_for_user(
        raw_direction,
        mirror_preview=mirror_preview,
    )


def calibration_angle_warning(calibration_offset: float) -> str:
    if abs(calibration_offset) > MAX_CALIBRATION_HEAD_ANGLE_DEGREES:
        return CALIBRATION_ANGLE_WARNING_TEXT
    return ""


def calibration_over_max_warning(measured_offset: float) -> str:
    return (
        f"Calibration is {measured_offset:+.1f}°, "
        f"{abs(measured_offset):.1f}° is greater than "
        f"{MAX_CALIBRATION_HEAD_ANGLE_DEGREES:.0f} degrees. "
        "Recalibrate and re-adjust the camera."
    )


def _dimension_tick(canvas: tk.Canvas, x: float, y: float, *, vertical: bool, color: str, size: int = 7) -> None:
    if vertical:
        canvas.create_line(x - size, y, x + size, y, fill=color, width=2)
    else:
        canvas.create_line(x, y - size, x, y + size, fill=color, width=2)


def _pool_water_photo(width: int, height: int):
    if Image is None or ImageTk is None or not POOL_WATER_IMAGE.is_file():
        return None
    water = Image.open(POOL_WATER_IMAGE).convert("RGB")
    water = water.resize((width, height), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(water)


def draw_pool_geometry_diagram(canvas: tk.Canvas) -> None:
    """Bird's-eye pool, lanes, chair, and d1/d2/d3 dimension marks."""
    color = "#1e4d8c"
    deck = "#edd9c0"
    width = int(canvas.cget("width"))
    height = int(canvas.cget("height"))
    left, top, right, bottom = 18, 16, width - 18, height - 16
    pool_bottom = top + int((bottom - top) * 0.58)
    pool_left = left + 10
    pool_right = right - 10
    canvas.create_rectangle(left, top, right, bottom, fill=deck, outline="#cfcfcf")
    water_w = int(pool_right - pool_left)
    water_h = int(pool_bottom - (top + 10))
    photo = _pool_water_photo(max(water_w, 1), max(water_h, 1))
    if photo is not None:
        canvas.pool_water_photo = photo
        canvas.create_image(
            pool_left,
            top + 10,
            image=photo,
            anchor="nw",
        )
    else:
        canvas.create_rectangle(
            pool_left,
            top + 10,
            pool_right,
            pool_bottom,
            fill="#4db8e8",
            outline="",
        )
    canvas.create_rectangle(
        pool_left,
        top + 10,
        pool_right,
        pool_bottom,
        fill="",
        outline="#2b6d8a",
        width=2,
    )
    third = (pool_right - pool_left) / 3.0
    left_div = pool_left + third
    right_div = pool_left + 2 * third
    center_x = (pool_left + pool_right) / 2.0
    canvas.create_line(left_div, top + 10, left_div, pool_bottom, fill="#2b6d8a", width=2)
    canvas.create_line(right_div, top + 10, right_div, pool_bottom, fill="#2b6d8a", width=2)
    label_y = (top + 10 + pool_bottom) / 2.0
    canvas.create_text(
        (pool_left + left_div) / 2.0,
        label_y,
        text="LEFT",
        fill=color,
        font=("Helvetica", 16, "bold"),
    )
    canvas.create_text(
        center_x,
        label_y,
        text="CENTER",
        fill=color,
        font=("Helvetica", 16, "bold"),
    )
    canvas.create_text(
        (right_div + pool_right) / 2.0,
        label_y,
        text="RIGHT",
        fill=color,
        font=("Helvetica", 16, "bold"),
    )

    dim_y = pool_bottom + 28
    _dimension_tick(canvas, left_div, dim_y, vertical=False, color=color)
    _dimension_tick(canvas, center_x, dim_y, vertical=False, color=color)
    canvas.create_line(left_div, dim_y, center_x, dim_y, fill=color, width=2)
    canvas.create_text(
        (left_div + center_x) / 2.0,
        dim_y - 12,
        text="d1",
        fill=color,
        font=("Helvetica", 13),
    )
    _dimension_tick(canvas, center_x, dim_y, vertical=False, color=color)
    _dimension_tick(canvas, right_div, dim_y, vertical=False, color=color)
    canvas.create_line(center_x, dim_y, right_div, dim_y, fill=color, width=2)
    canvas.create_text(
        (center_x + right_div) / 2.0,
        dim_y - 12,
        text="d2",
        fill=color,
        font=("Helvetica", 13),
    )

    chair_y = bottom - 42
    chair_top = chair_y - 18
    canvas.create_rectangle(
        center_x - 11,
        chair_top,
        center_x + 11,
        chair_top + 14,
        outline="#4a4a4a",
        width=2,
    )
    canvas.create_rectangle(
        center_x - 13,
        chair_top + 14,
        center_x + 13,
        chair_y + 8,
        outline="#4a4a4a",
        width=2,
    )
    _dimension_tick(canvas, center_x, pool_bottom, vertical=True, color=color)
    _dimension_tick(canvas, center_x, chair_top, vertical=True, color=color)
    canvas.create_line(center_x, pool_bottom, center_x, chair_top, fill=color, width=2)
    canvas.create_text(
        center_x + 16,
        (pool_bottom + chair_top) / 2.0,
        text="d3",
        fill=color,
        font=("Helvetica", 13),
        anchor="w",
    )


def create_direction_log() -> FaceDirectionLog:
    return FaceDirectionLog(
        log_path=FACE_DIRECTION_LOG_FILE,
        window_duration_seconds=WINDOW_DURATION_SECONDS,
        required_dwell_seconds=REQUIRED_DIRECTION_DWELL_SECONDS,
        flush_interval_seconds=CSV_FLUSH_INTERVAL_SECONDS,
    )


@dataclass(frozen=True)
class PoolDistances:
    """Pool geometry; all three distances must use the same unit."""

    d1: float = 10.0
    d2: float = 10.0
    d3: float = 5.0

    @classmethod
    def parse(cls, values: list[str]) -> "PoolDistances":
        if len(values) != 3:
            raise ValueError("Enter all three distances.")
        try:
            numbers = [float(value.strip()) for value in values]
        except ValueError as exc:
            raise ValueError("D1, D2, and D3 must be numeric distances.") from exc
        if not all(math.isfinite(value) and value > 0.0 for value in numbers):
            raise ValueError("D1, D2, and D3 must be finite and greater than zero.")
        return cls(*numbers)

    def boundary_angles(self) -> tuple[float, float]:
        """Return positive left/right center-buffer magnitudes in degrees."""
        return boundary_angles_from_distances(
            self.d1,
            self.d2,
            self.d3,
            MAX_CENTER_ANGLE_DEGREES,
        )


class HeadTracker:
    """Own the webcam and MediaPipe resources used by the GUI."""

    def __init__(self) -> None:
        self.capture: cv2.VideoCapture | None = None
        self.video_landmarker = None
        self.image_landmarker = None
        self.detector = None
        self._start_time = 0.0
        self._last_timestamp = -1

    def open(self, camera_index: int = 0) -> None:
        if self.capture is not None:
            return
        if APP_VISION_IMPORT_ERROR is not None:
            raise RuntimeError(
                "Camera monitoring requires opencv-python, mediapipe, and Pillow."
            ) from APP_VISION_IMPORT_ERROR
        ensure_model(LANDMARKER_PATH, LANDMARKER_URL)
        ensure_model(DETECTOR_PATH, DETECTOR_URL)
        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                "Could not open the webcam. Check camera permissions and try again."
            )

        base = dict(
            num_faces=1,
            min_face_detection_confidence=0.15,
            min_face_presence_confidence=0.15,
            min_tracking_confidence=0.15,
            output_facial_transformation_matrixes=True,
        )
        try:
            self.video_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(LANDMARKER_PATH)
                    ),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    **base,
                )
            )
            self.image_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(LANDMARKER_PATH)
                    ),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE,
                    **base,
                )
            )
            self.detector = mp.tasks.vision.FaceDetector.create_from_options(
                mp.tasks.vision.FaceDetectorOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(DETECTOR_PATH)
                    ),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE,
                    min_detection_confidence=0.3,
                )
            )
        except Exception:
            capture.release()
            self.close()
            raise

        self.capture = capture
        self._start_time = time.monotonic()
        self._last_timestamp = -1

    def read_frame(self):
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        if not ok:
            return None
        return frame

    def estimate_yaw(self, frame, eye_ear_side: str | None = None):
        timestamp = int((time.monotonic() - self._start_time) * 1000)
        timestamp = max(timestamp, self._last_timestamp + 1)
        self._last_timestamp = timestamp
        return detect_head(
            frame,
            timestamp,
            self.video_landmarker,
            self.image_landmarker,
            self.detector,
            eye_ear_side,
        )

    def read(self):
        """Read and analyze one frame (used by calibration)."""
        frame = self.read_frame()
        if frame is None:
            return None, None
        return frame, self.estimate_yaw(frame)

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        for name in ("video_landmarker", "image_landmarker", "detector"):
            resource = getattr(self, name)
            if resource is not None:
                resource.close()
                setattr(self, name, None)


class LifeguardApp:
    """Tkinter controller for the complete five-screen flow."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        tracker_factory: Callable[[], HeadTracker] = HeadTracker,
        direction_log_factory: Callable[[], FaceDirectionLog] = create_direction_log,
        monitoring_clock: Callable[[], float] = time.monotonic,
        schedule_monitoring_callbacks: bool = True,
    ) -> None:
        self.root = root
        self.root.title("Lifeguard Scan Monitor")
        self.root.geometry("1000x650")
        self.root.minsize(820, 540)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.distances = PoolDistances()
        self.measured_calibration_offset = 0.0
        self.calibration_offset = 0.0
        self.eye_ear_side = "left"
        self.tracker_factory = tracker_factory
        self.monitoring_clock = monitoring_clock
        self.schedule_monitoring_callbacks = schedule_monitoring_callbacks
        # FaceDirectionLog truncates the session CSV here exactly once at app
        # startup; changing screens only resets its in-memory scan window.
        self.direction_log = direction_log_factory()
        self.monitoring_profiler: MonitoringLoopProfiler | None = None
        self.tracker: HeadTracker | None = None
        self.after_ids: set[str] = set()
        self.calibration_samples: list[float] = []
        self.photo = None
        self.preview_canvas: tk.Canvas | None = None
        self.monitoring_panel_host: tk.Frame | None = None
        self.monitoring_update_callback: Callable[[], None] | None = None
        self.monitoring_alert_var: tk.StringVar | None = None
        self.monitoring_alert_label: ttk.Label | None = None
        self.monitoring_hint_var: tk.StringVar | None = None
        self.monitoring_hint_label: ttk.Label | None = None
        self.calibration_warning_var: tk.StringVar | None = None
        self.calibration_warning_label: ttk.Label | None = None
        self._keep_scanning_process: subprocess.Popen | None = None
        self.last_spoken_direction: str | None = None
        self.alarm_armed = False

        self.style = ttk.Style()
        self.style.configure("Title.TLabel", font=("Helvetica", 30, "bold"))
        self.style.configure("Heading.TLabel", font=("Helvetica", 20, "bold"))
        self.style.configure("Big.TButton", font=("Helvetica", 16), padding=14)
        self.style.configure("Metric.TLabel", font=("Helvetica", 18))
        self.show_welcome()

    def _clear(self, *, keep_camera: bool = False) -> ttk.Frame:
        self._stop_keep_scanning()
        self.last_spoken_direction = None
        self.alarm_armed = False
        self._finish_monitoring_profile()
        self._cancel_callbacks()
        if not keep_camera:
            self._close_tracker()
        for child in self.root.winfo_children():
            child.destroy()
        self.monitoring_update_callback = None
        self.preview_canvas = None
        self.monitoring_panel_host = None
        self.monitoring_alert_var = None
        self.monitoring_alert_label = None
        self.monitoring_hint_var = None
        self.monitoring_hint_label = None
        self.calibration_warning_var = None
        self.calibration_warning_label = None
        frame = ttk.Frame(self.root, padding=32)
        frame.pack(fill="both", expand=True)
        return frame

    def _finish_monitoring_profile(self) -> None:
        if self.monitoring_profiler is not None:
            self.monitoring_profiler.finish()

    def _schedule(self, delay_ms: int, callback: Callable[[], None]) -> None:
        callback_id = ""

        def wrapped() -> None:
            self.after_ids.discard(callback_id)
            callback()

        callback_id = self.root.after(delay_ms, wrapped)
        self.after_ids.add(callback_id)

    def _cancel_callbacks(self) -> None:
        for callback_id in self.after_ids:
            try:
                self.root.after_cancel(callback_id)
            except tk.TclError:
                pass
        self.after_ids.clear()

    def _close_tracker(self) -> None:
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None

    def _open_tracker(self) -> bool:
        if self.tracker is not None:
            return True
        tracker = self.tracker_factory()
        try:
            tracker.open()
        except Exception as exc:
            tracker.close()
            messagebox.showerror("Camera unavailable", str(exc), parent=self.root)
            return False
        self.tracker = tracker
        return True

    def show_welcome(self) -> None:
        frame = self._clear()
        content = ttk.Frame(frame)
        content.place(relx=0.5, rely=0.5, anchor="center")
        ttk.Label(content, text="LIFEGUARD", style="Title.TLabel").pack(pady=(0, 14))
        ttk.Label(
            content,
            text="Stay attentive. Scan the pool every 30 seconds.",
            font=("Helvetica", 16),
        ).pack(pady=(0, 36))
        ttk.Button(
            content,
            text="Set Pool Distances",
            style="Big.TButton",
            command=self.show_thresholds,
        ).pack()

    def show_thresholds(self) -> None:
        frame = self._clear()
        ttk.Label(frame, text="Pool Geometry", style="Title.TLabel").pack(
            pady=(0, 20)
        )
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True)
        diagram = tk.Canvas(
            body,
            width=500,
            height=400,
            background="#f7f7f5",
            highlightthickness=1,
            highlightbackground="#d0d0d0",
        )
        diagram.grid(row=0, column=0, rowspan=2, padx=(0, 28), sticky="n")

        form = ttk.Frame(body)
        form.grid(row=0, column=1, sticky="nw", pady=12)
        defaults = (self.distances.d1, self.distances.d2, self.distances.d3)
        entries: list[ttk.Entry] = []
        fields = (
            ("D1", "divider 1 to centerline"),
            ("D2", "divider 2 to centerline"),
            ("D3", "chair to pool edge"),
        )
        for row, ((name, hint), value) in enumerate(zip(fields, defaults)):
            ttk.Label(form, text=name, font=("Helvetica", 18, "bold")).grid(
                row=row * 2, column=0, sticky="e", padx=(0, 12), pady=(10, 0)
            )
            entry = ttk.Entry(form, width=16, font=("Helvetica", 16))
            entry.insert(0, f"{value:g}")
            entry.grid(row=row * 2, column=1, pady=(10, 0), sticky="w")
            ttk.Label(
                form, text="distance units", foreground="#666666"
            ).grid(row=row * 2, column=2, sticky="w", padx=(10, 0), pady=(10, 0))
            ttk.Label(
                form, text=hint, foreground="#888888", font=("Helvetica", 11)
            ).grid(row=row * 2 + 1, column=1, sticky="w", pady=(2, 4))
            entries.append(entry)

        error_var = tk.StringVar()
        ttk.Label(
            form, textvariable=error_var, foreground="#b00020", font=("Helvetica", 12)
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))

        def continue_to_calibration() -> None:
            try:
                self.distances = PoolDistances.parse(
                    [entry.get() for entry in entries]
                )
            except ValueError as exc:
                error_var.set(str(exc))
                entries[0].focus_set()
                return
            self.show_calibration_overview()

        ttk.Button(
            body,
            text="Next: Calibration",
            style="Big.TButton",
            command=continue_to_calibration,
        ).grid(row=1, column=1, sticky="ew", pady=(24, 0))
        body.columnconfigure(1, weight=1)
        # Paint ttk fields before the pool photo so macOS Aqua does not wait
        # for a mouse move to show D1/D2/D3.
        self.root.update_idletasks()
        draw_pool_geometry_diagram(diagram)
        self.root.update_idletasks()
        form.event_generate("<Motion>", x=1, y=1)

    def show_calibration_overview(self) -> None:
        frame = self._clear()
        content = ttk.Frame(frame)
        content.place(relx=0.5, rely=0.5, anchor="center")
        ttk.Label(content, text="Calibration", style="Title.TLabel").pack(
            pady=(0, 16)
        )
        ttk.Label(
            content,
            text="Look straight at the pool.",
            font=("Helvetica", 16),
            justify="center",
            wraplength=680,
        ).pack(pady=(0, 36))
        ttk.Button(
            content,
            text="Next",
            style="Big.TButton",
            command=self.show_calibration,
        ).pack()

    def show_calibration(self) -> None:
        frame = self._clear()
        ttk.Label(frame, text="Calibration", style="Title.TLabel").pack(pady=(30, 18))
        ttk.Label(
            frame,
            text="Look straight ahead",
            font=("Helvetica", 22, "bold"),
        ).pack(pady=12)
        countdown_var = tk.StringVar(value=str(CALIBRATION_SECONDS))
        ttk.Label(
            frame, textvariable=countdown_var, font=("Helvetica", 72, "bold")
        ).pack(pady=24)
        status_var = tk.StringVar(value="Preparing camera…")
        ttk.Label(frame, textvariable=status_var, font=("Helvetica", 13)).pack()
        self.calibration_samples = []

        if self._open_tracker():
            status_var.set("Look straight ahead. Measurement starts after 1 second.")
        else:
            status_var.set("Camera unavailable. Return and try calibration again.")
            return

        started_at = time.monotonic()
        deadline = started_at + CALIBRATION_SECONDS

        def tick() -> None:
            now = time.monotonic()
            elapsed = now - started_at
            remaining = max(0, int(deadline - now + 0.999))
            countdown_var.set(str(remaining))
            if self.tracker is not None:
                _, yaw = self.tracker.read()
                if elapsed < CALIBRATION_WARMUP_SECONDS:
                    status_var.set(
                        "Look straight ahead. Ignoring the first second."
                    )
                elif (
                    yaw is not None
                    and in_calibration_sample_window(
                        elapsed,
                        CALIBRATION_SECONDS,
                        CALIBRATION_WARMUP_SECONDS,
                    )
                ):
                    self.calibration_samples.append(yaw)
                    status_var.set(
                        f"Measuring… {len(self.calibration_samples)} valid samples"
                    )
                else:
                    status_var.set(
                        "No face detected; keep looking straight ahead."
                    )
            if remaining > 0:
                self._schedule(100, tick)
                return
            calibration_offset = average_yaw_samples(self.calibration_samples)
            if calibration_offset is None:
                countdown_var.set("—")
                status_var.set(
                    "No valid face samples were captured. Please retry calibration."
                )
                ttk.Button(
                    frame,
                    text="Retry Calibration",
                    style="Big.TButton",
                    command=self.show_calibration,
                ).pack(pady=18)
                return
            self.measured_calibration_offset = calibration_offset
            self.calibration_offset = calibration_offset
            self.eye_ear_side = "right" if self.calibration_offset < 0 else "left"
            self.show_start()

        self._schedule(0, tick)

    def show_start(self) -> None:
        self.direction_log.flush()
        frame = self._clear(keep_camera=True)
        play_alert("calibration_done")
        content = ttk.Frame(frame)
        content.place(relx=0.5, rely=0.5, anchor="center")
        ttk.Label(content, text="Calibration Complete", style="Title.TLabel").pack(
            pady=(0, 16)
        )
        ttk.Label(
            content,
            text=(
                f"Straight-ahead raw yaw offset: {self.calibration_offset:+.1f}°\n"
                f"Physical center: "
                f"−{self.distances.boundary_angles()[0]:.1f}° to "
                f"+{self.distances.boundary_angles()[1]:.1f}°"
            ),
            font=("Helvetica", 15),
            justify="center",
        ).pack(pady=(0, 32))
        over_max = (
            abs(self.measured_calibration_offset) > MAX_CALIBRATION_HEAD_ANGLE_DEGREES
        )
        if over_max:
            ttk.Label(
                content,
                text=calibration_over_max_warning(self.measured_calibration_offset),
                foreground="#b00020",
                font=("Helvetica", 16),
                justify="center",
            ).pack(pady=(0, 18))
        else:
            ttk.Button(
                content,
                text="Start Monitoring",
                style="Big.TButton",
                command=self.show_monitoring,
            ).pack()
        ttk.Button(
            content,
            text="Recalibrate",
            style="Big.TButton",
            command=self.show_calibration_overview,
        ).pack(pady=(18, 0) if not over_max else 0)

    def _stop_keep_scanning(self) -> None:
        proc = self._keep_scanning_process
        self._keep_scanning_process = None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()

    def _maybe_play_keep_scanning(self, alert_text: str, hint_text: str) -> None:
        if not self.alarm_armed or not (alert_text or hint_text): # first round alarm or empty scan text (means scan fufilled)
            self._stop_keep_scanning()
            return
        proc = self._keep_scanning_process  # stores afplay handle in proc
        if proc is None or proc.poll() is not None:  # if afplay handle doesn't exist or afplay not playing (can't be null or already fall through
            self._keep_scanning_process = play_alert("keep_scanning") # else create a new handle

    def show_monitoring(self) -> None:
        if not self._open_tracker():
            return
        frame = self._clear(keep_camera=True)
        self.direction_log.reset_window()
        self.alarm_armed = False
        frame.columnconfigure(0, weight=1, minsize=PREVIEW_WIDTH)
        frame.columnconfigure(1, weight=0, minsize=SIDE_PANEL_WIDTH)
        frame.rowconfigure(2, weight=1, minsize=PREVIEW_HEIGHT)

        ttk.Label(frame, text="Pool Monitoring", style="Title.TLabel").grid(
            row=0, column=0, columnspan=2, pady=(0, 20)
        )
        calibration_warning_var = tk.StringVar(
            value=calibration_angle_warning(self.measured_calibration_offset)
        )
        calibration_warning_label = ttk.Label(
            frame,
            textvariable=calibration_warning_var,
            foreground="#b00020",
            font=("Helvetica", 20, "bold"),
            justify="center",
            wraplength=PREVIEW_WIDTH + SIDE_PANEL_WIDTH,
        )
        calibration_warning_label.grid(
            row=1,
            column=0,
            columnspan=2,
            pady=(0, 14),
        )
        self.calibration_warning_var = calibration_warning_var
        self.calibration_warning_label = calibration_warning_label

        preview_canvas = tk.Canvas(
            frame,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            highlightthickness=0,
            background="#1a1a1a",
        )
        preview_canvas.grid(row=2, column=0, sticky="n", padx=(0, 24))
        self.preview_canvas = preview_canvas
        preview_image_id = preview_canvas.create_image(
            PREVIEW_WIDTH // 2,
            PREVIEW_HEIGHT // 2,
            anchor="center",
            state="hidden",
        )
        preview_status_id = preview_canvas.create_text(
            PREVIEW_WIDTH // 2,
            PREVIEW_HEIGHT // 2,
            text="Starting camera…",
            fill="white",
            font=("Helvetica", 16),
        )

        panel_host = tk.Frame(
            frame,
            width=SIDE_PANEL_WIDTH,
            height=PREVIEW_HEIGHT,
        )
        panel_host.grid(row=2, column=1, sticky="n")
        panel_host.grid_propagate(False)
        self.monitoring_panel_host = panel_host
        panel = ttk.Frame(panel_host, padding=24)
        panel.place(x=0, y=0, width=SIDE_PANEL_WIDTH, height=PREVIEW_HEIGHT)
        angle_var = tk.StringVar(value="Physical head angle: —")
        direction_var = tk.StringVar(value="NO FACE")
        dwell_var = tk.StringVar(
            value=(
                f"Last {WINDOW_DURATION_SECONDS:g} s dwell — "
                "L 0.0 / C 0.0 / R 0.0 s"
            )
        )
        alert_text = scan_warning_text(self.direction_log.window_compliant)
        hint_text = look_more_text(
            self.direction_log.window_compliant,
            self.direction_log.duration_totals,
            required_dwell_seconds=self.direction_log.required_dwell_seconds,
        )
        alert_var = tk.StringVar(value="")
        hint_var = tk.StringVar(value="")
        ttk.Label(
            panel,
            textvariable=angle_var,
            style="Metric.TLabel",
            wraplength=SIDE_PANEL_WRAPLENGTH,
        ).pack(pady=14)
        direction_label = ttk.Label(
            panel,
            textvariable=direction_var,
            font=("Helvetica", 34, "bold"),
            wraplength=SIDE_PANEL_WRAPLENGTH,
            justify="center",
        )
        direction_label.pack(pady=22)
        ttk.Label(
            panel,
            textvariable=dwell_var,
            font=("Helvetica", 12),
            wraplength=SIDE_PANEL_WRAPLENGTH,
        ).pack(pady=8)
        alert_label = ttk.Label(
            panel,
            textvariable=alert_var,
            foreground="#b00020",
            font=("Helvetica", 24, "bold"),
            wraplength=SIDE_PANEL_WRAPLENGTH,
            justify="center",
        )
        alert_label.pack(pady=(20, 4))
        hint_label = ttk.Label(
            panel,
            textvariable=hint_var,
            foreground="#b00020",
            font=("Helvetica", 14, "bold"),
            wraplength=SIDE_PANEL_WRAPLENGTH,
            justify="center",
        )
        hint_label.pack(pady=(0, 16))
        self.monitoring_alert_var = alert_var
        self.monitoring_alert_label = alert_label
        self.monitoring_hint_var = hint_var
        self.monitoring_hint_label = hint_label
        ttk.Button(panel, text="Stop", command=self.show_start).pack(side="bottom")

        left_buffer, right_buffer = self.distances.boundary_angles()
        estimator = HeadDirectionEstimator(
            calibration_yaw_offset=self.calibration_offset,
            left_center_degrees=left_buffer,
            right_center_degrees=right_buffer,
            smoothing_frames=HEAD_DIRECTION_SMOOTHING_FRAMES,
        )
        latest_yaw: float | None = None
        latest_direction = "no face"
        next_processing_at = 0.0
        self.last_spoken_direction = None
        self.monitoring_profiler = MonitoringLoopProfiler()
        profiler = self.monitoring_profiler

        def update_frame() -> None:
            nonlocal latest_yaw, latest_direction, next_processing_at
            if self.tracker is None:
                return

            profile_loop = profiler.should_collect()
            loop_started = time.perf_counter() if profile_loop else 0.0
            if not profile_loop:
                profiler.finish_if_elapsed()

            stage_started = time.perf_counter() if profile_loop else 0.0
            frame_bgr = self.tracker.read_frame()
            if profile_loop:
                profiler.record(
                    PROFILE_FRAME_CAPTURE,
                    time.perf_counter() - stage_started,
                )

            now = self.monitoring_clock()
            stage_started = time.perf_counter() if profile_loop else 0.0
            if frame_bgr is not None:
                # Analyze the original frame in HeadTracker.read(). Mirror only
                # this preview; direction labels remain the lifeguard's physical
                # left/center/right.
                display_frame = prepare_preview_frame(
                    frame_bgr,
                    mirror=MIRROR_PREVIEW,
                )
                rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                self.photo = preview_photoimage(Image.fromarray(rgb))
                preview_canvas.itemconfigure(
                    preview_image_id,
                    image=self.photo,
                    state="normal",
                )
                preview_canvas.itemconfigure(preview_status_id, text="")
            else:
                preview_canvas.itemconfigure(preview_image_id, state="hidden")
                preview_canvas.itemconfigure(
                    preview_status_id,
                    text="Camera frame unavailable",
                )
            if profile_loop:
                profiler.record(
                    PROFILE_PREVIEW_RENDER,
                    time.perf_counter() - stage_started,
                )

            totals: dict[str, float] | None = None
            if now >= next_processing_at:
                stage_started = time.perf_counter() if profile_loop else 0.0
                raw_yaw = (
                    self.tracker.estimate_yaw(frame_bgr, self.eye_ear_side)
                    if frame_bgr is not None
                    else None
                )
                latest_yaw, latest_direction = classify_direction_sample(
                    raw_yaw,
                    estimator,
                    mirror_preview=MIRROR_PREVIEW,
                )
                if profile_loop:
                    profiler.record(
                        PROFILE_HEAD_ANALYSIS,
                        time.perf_counter() - stage_started,
                    )

                stage_started = time.perf_counter() if profile_loop else 0.0
                self.direction_log.record(
                    now,
                    latest_direction,
                )
                totals = self.direction_log.duration_totals
                if profile_loop:
                    profiler.record(
                        PROFILE_WINDOW_AND_CSV,
                        time.perf_counter() - stage_started,
                    )
                next_processing_at = now + PROCESSING_INTERVAL_SECONDS
            elif frame_bgr is None:
                # Clear stale UI state immediately, even between analysis ticks.
                latest_yaw = None
                latest_direction = "no face"
                estimator.reset()

            stage_started = time.perf_counter() if profile_loop else 0.0
            if totals is not None:
                dwell_var.set(
                    f"Last {WINDOW_DURATION_SECONDS:g} s dwell — "
                    f"L {totals['LEFT']:.1f} / "
                    f"C {totals['CENTER']:.1f} / "
                    f"R {totals['RIGHT']:.1f} s"
                )
            if latest_yaw is None:
                angle_var.set("Physical head angle: —")
                direction_var.set("NO FACE")
                current_direction = "no face"
            else:
                angle_var.set(f"Physical head angle: {latest_yaw:+.1f}°")
                direction_var.set(latest_direction.upper())
                current_direction = latest_direction
            if current_direction != self.last_spoken_direction:
                play_alert(direction_alert_name(current_direction))
                self.last_spoken_direction = current_direction

            window_compliant = self.direction_log.window_compliant
            if window_compliant:
                self.alarm_armed = True
            alert_text = scan_warning_text(window_compliant)
            hint_text = look_more_text(
                window_compliant,
                self.direction_log.duration_totals,
                required_dwell_seconds=self.direction_log.required_dwell_seconds,
            )
            if (self.alarm_armed == True):
                alert_var.set(alert_text)
                hint_var.set(hint_text)
            self._maybe_play_keep_scanning(alert_text, hint_text)
            if self.schedule_monitoring_callbacks:
                self._schedule(PREVIEW_INTERVAL_MS, update_frame)
            if profile_loop:
                profiler.record(
                    PROFILE_UI_AND_STATE,
                    time.perf_counter() - stage_started,
                )
                profiler.record(
                    PROFILE_TOTAL_LOOP,
                    time.perf_counter() - loop_started,
                )
                profiler.finish_if_elapsed()

        self.monitoring_update_callback = update_frame
        if self.schedule_monitoring_callbacks:
            self._schedule(0, update_frame)

    def close(self) -> None:
        self._stop_keep_scanning()
        self._finish_monitoring_profile()
        self._cancel_callbacks()
        self._close_tracker()
        self.direction_log.close()
        self.root.destroy()


def run_smoke_test() -> None:
    """Create and traverse non-camera screens, then exit."""
    with TemporaryDirectory() as temporary_directory:
        root = tk.Tk()
        root.withdraw()
        app = LifeguardApp(
            root,
            direction_log_factory=lambda: FaceDirectionLog(
                log_path=Path(temporary_directory) / "face_dir_log.csv"
            ),
        )
        app.show_thresholds()
        app.show_calibration_overview()
        app.show_start()
        root.update_idletasks()
        app.close()
    print("GUI smoke test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="open and close non-camera screens to verify Tkinter startup",
    )
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    root = tk.Tk()
    LifeguardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
