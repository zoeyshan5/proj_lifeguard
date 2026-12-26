#!/usr/bin/env python3
"""Estimate a lifeguard's physical head yaw and left/center/right direction.

MediaPipe Face Landmarker returns 478 landmarks per face. Raw yaw comes from
the face's 4x4 pose matrix. Frames are analyzed unmirrored. The MediaPipe
transformation yaw sign was verified against recorded physical turns:

  physical yaw = raw camera yaw - calibration yaw offset

Negative physical yaw is the lifeguard's left; positive physical yaw is the
lifeguard's right. This sign is verified by the recorded ``left.MOV`` and
``right.MOV`` turns. The preview may be mirrored for familiarity, but the
analysis and labels must not be mirrored.

On a low-angle camera the full-frame landmarker can drop the face during
sharper turns. When that happens, a MediaPipe face detector crops the
face and the landmarker runs again on that crop.
"""

from __future__ import annotations

import math
import ssl
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

try:
    import cv2
    import mediapipe as mp
    import numpy as np
except ImportError as exc:  # Pure direction/geometry helpers remain testable.
    cv2 = None
    mp = None
    np = None
    VISION_IMPORT_ERROR = exc
else:
    VISION_IMPORT_ERROR = None

ROOT = Path(__file__).resolve().parent
LANDMARKER_PATH = ROOT / "models" / "face_landmarker.task"
DETECTOR_PATH = ROOT / "models" / "blaze_face_full_range.tflite"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_full_range/float16/latest/blaze_face_full_range.tflite"
)

# Default physical center buffers. The GUI supplies asymmetric values derived
# from pool geometry.
DEFAULT_CENTER_DEGREES = 10.0
CROP_PADDING = 0.45

# Subject left/right. 234/454 are ear-height face-oval points, not a
# dedicated MediaPipe ear group.
LEFT_EYE_OUTER = 263
RIGHT_EYE_OUTER = 33
LEFT_EAR = 454
RIGHT_EAR = 234


def require_vision_dependencies() -> None:
    if VISION_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Head detection requires opencv-python, mediapipe, and numpy."
        ) from VISION_IMPORT_ERROR


def boundary_angles_from_distances(
    d1: float,
    d2: float,
    d3: float,
    max_center_angle_degrees: float | None = None,
) -> tuple[float, float]:
    """Return positive left/right center buffers from pool distances.

    D1 and D2 are horizontal divider-to-centerline distances. D3 is the
    perpendicular chair-to-pool-edge distance. All must share one unit.
    """
    distances = (d1, d2, d3)
    if not all(math.isfinite(value) and value > 0.0 for value in distances):
        raise ValueError("D1, D2, and D3 must be finite and greater than zero.")
    angles = (
        math.degrees(math.atan(d1 / d3)),
        math.degrees(math.atan(d2 / d3)),
    )
    if max_center_angle_degrees is None:
        return angles
    if (
        not math.isfinite(max_center_angle_degrees)
        or max_center_angle_degrees <= 0.0
        or max_center_angle_degrees >= 90.0
    ):
        raise ValueError("Maximum center angle must be between 0 and 90 degrees.")
    return tuple(min(angle, max_center_angle_degrees) for angle in angles)


def in_calibration_sample_window(
    elapsed_seconds: float,
    duration_seconds: float = 10.0,
    warmup_seconds: float = 1.0,
) -> bool:
    """Whether a sample belongs to the post-warmup calibration interval."""
    return warmup_seconds <= elapsed_seconds < duration_seconds


def ensure_model(path: Path, url: str) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} ...")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    cafile = "/etc/ssl/cert.pem"
    context = ssl.create_default_context(cafile=cafile) if Path(cafile).exists() else ssl.create_default_context()
    with urllib.request.urlopen(request, context=context) as response, path.open("wb") as handle:
        handle.write(response.read())


def yaw_degrees_from_matrix(matrix: np.ndarray) -> float:
    """Yaw of a MediaPipe facial transformation matrix, in degrees.

    Negative yaw means the nose points toward the left side of the frame.
    That sign was checked on jw_ex1.MOV: frames where the nose sits left of
    the eye midpoint produce a negative angle, and the angle grows as the
    turn gets stronger.
    """
    require_vision_dependencies()
    rotation = np.array(matrix, dtype=np.float64)[:3, :3].copy()
    column_norms = np.linalg.norm(rotation, axis=0)
    column_norms[column_norms < 1e-8] = 1.0
    rotation /= column_norms
    left, _, right = np.linalg.svd(rotation)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    horizontal = np.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    return float(np.degrees(np.arctan2(-rotation[2, 0], horizontal)))


def yaw_degrees_from_eye_ear(eye, ear) -> float:
    """Yaw from one outer-eye + ear pair, in degrees.

    Negative yaw means the eye sits to the left of the ear in the
    unmirrored frame (looking left), matching yaw_degrees_from_matrix.
    """
    return math.degrees(math.atan2(eye.x - ear.x, eye.y - ear.y))


def _eye_ear_points(landmarks, eye_idx: int, ear_idx: int):
    if max(eye_idx, ear_idx) >= len(landmarks):
        return None
    eye = landmarks[eye_idx]
    ear = landmarks[ear_idx]
    if not all(math.isfinite(v) for v in (eye.x, eye.y, ear.x, ear.y)):
        return None
    return eye, ear


def check_eye_ear(landmarks, eye_ear_side: str | None) -> float | None:
    """Two-point yaw when the pose matrix is missing. Prefer one face side."""
    if landmarks is None or eye_ear_side not in ("left", "right"):
        return None
    right = _eye_ear_points(landmarks, RIGHT_EYE_OUTER, RIGHT_EAR)
    left = _eye_ear_points(landmarks, LEFT_EYE_OUTER, LEFT_EAR)
    if eye_ear_side == "right":
        preferred, other = right, left
    else:
        preferred, other = left, right
    pair = preferred or other
    if pair is None:
        return None
    yaw = yaw_degrees_from_eye_ear(*pair)
    # TEMP/DEBUG: remove this print; only fires when eye-ear fallback returns a yaw.
    print(f"[TEMP DEBUG] check_eye_ear yaw={yaw} side={'designated' if preferred else 'other'}")
    return yaw


def classify_direction(
    physical_yaw_degrees: float,
    left_center_degrees: float = DEFAULT_CENTER_DEGREES,
    right_center_degrees: float | None = None,
) -> str:
    """Classify physical yaw using asymmetric center buffers.

    ``left_center_degrees`` and ``right_center_degrees`` are positive
    magnitudes. Center is the interval ``(-left, +right)``.
    """
    if right_center_degrees is None:
        right_center_degrees = left_center_degrees
    _validate_estimator_values(0.0, left_center_degrees, right_center_degrees)
    if physical_yaw_degrees <= -left_center_degrees:
        return "left"
    if physical_yaw_degrees >= right_center_degrees:
        return "right"
    return "center"


def map_direction_for_user(direction: str, *, mirror_preview: bool) -> str:
    """Map raw classifier output to the direction seen in the preview."""
    normalized = direction.strip().lower()
    valid_directions = {"left", "center", "right", "no face"}
    if normalized not in valid_directions:
        raise ValueError("Direction must be left, center, right, or no face.")
    if not mirror_preview:
        return normalized
    if normalized == "left":
        return "right"
    if normalized == "right":
        return "left"
    return normalized


def _validate_estimator_values(
    calibration_yaw_offset: float,
    left_center_degrees: float,
    right_center_degrees: float,
) -> None:
    values = (
        calibration_yaw_offset,
        left_center_degrees,
        right_center_degrees,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Yaw offset and center buffers must be finite numbers.")
    if left_center_degrees <= 0.0 or right_center_degrees <= 0.0:
        raise ValueError("Left and right center buffers must be greater than zero.")
    if left_center_degrees >= 90.0 or right_center_degrees >= 90.0:
        raise ValueError("Left and right center buffers must be less than 90 degrees.")


def physical_yaw(raw_yaw_degrees: float, calibration_yaw_offset: float) -> float:
    """Convert unmirrored camera yaw to the lifeguard's physical yaw."""
    if not math.isfinite(raw_yaw_degrees) or not math.isfinite(
        calibration_yaw_offset
    ):
        raise ValueError("Yaw values must be finite numbers.")
    return raw_yaw_degrees - calibration_yaw_offset


def average_yaw_samples(samples: Iterable[float]) -> float | None:
    """Average all finite calibration samples, or return ``None`` if empty."""
    valid = [float(sample) for sample in samples if math.isfinite(float(sample))]
    return sum(valid) / len(valid) if valid else None


@dataclass
class HeadDirectionEstimator:
    """Smooth raw yaw and produce fresh physical yaw/direction estimates."""

    calibration_yaw_offset: float = 0.0
    left_center_degrees: float = DEFAULT_CENTER_DEGREES
    right_center_degrees: float = DEFAULT_CENTER_DEGREES
    smoothing_frames: int = 5
    _recent_yaw: deque[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _validate_estimator_values(
            self.calibration_yaw_offset,
            self.left_center_degrees,
            self.right_center_degrees,
        )
        if self.smoothing_frames < 1:
            raise ValueError("Smoothing frames must be at least one.")
        self._recent_yaw = deque(maxlen=self.smoothing_frames)

    def reset(self) -> None:
        self._recent_yaw.clear()

    def update(self, raw_yaw_degrees: float | None) -> tuple[float | None, str]:
        """Return a new estimate; missing/invalid yaw clears all prior state."""
        if raw_yaw_degrees is None or not math.isfinite(raw_yaw_degrees):
            self.reset()
            return None, "no face"
        yaw = physical_yaw(raw_yaw_degrees, self.calibration_yaw_offset)
        self._recent_yaw.append(yaw)
        smoothed = sum(self._recent_yaw) / len(self._recent_yaw)
        return smoothed, classify_direction(
            smoothed,
            self.left_center_degrees,
            self.right_center_degrees,
        )


def _image(frame_bgr: np.ndarray) -> mp.Image:
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def _padded_crop(frame: np.ndarray, detection) -> tuple[np.ndarray, int, int] | None:
    box = detection.bounding_box
    height, width = frame.shape[:2]
    x0 = max(0, int(box.origin_x - CROP_PADDING * box.width))
    y0 = max(0, int(box.origin_y - CROP_PADDING * box.height))
    x1 = min(width, int(box.origin_x + (1.0 + CROP_PADDING) * box.width))
    y1 = min(height, int(box.origin_y + (1.0 + CROP_PADDING) * box.height))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return frame[y0:y1, x0:x1], x0, y0


def detect_head(
    frame,
    timestamp_ms,
    video_landmarker,
    image_landmarker,
    detector,
    eye_ear_side: str | None = None,
):
    """Return yaw degrees, or None if no face is detected."""
    require_vision_dependencies()
    result = video_landmarker.detect_for_video(_image(frame), timestamp_ms)
    landmarks = result.face_landmarks[0] if result.face_landmarks else None
    matrixes = result.facial_transformation_matrixes
    matrix = matrixes[0] if landmarks and matrixes else None

    if landmarks is None:
        detected = detector.detect(_image(frame))
        if detected.detections:
            cropped = _padded_crop(frame, detected.detections[0])
            if cropped is not None:
                crop, _, _ = cropped
                crop_result = image_landmarker.detect(_image(crop))
                if crop_result.face_landmarks:
                    landmarks = crop_result.face_landmarks[0]
                    crop_matrixes = crop_result.facial_transformation_matrixes
                    matrix = crop_matrixes[0] if crop_matrixes else None

    if matrix is not None:
        return yaw_degrees_from_matrix(matrix)
    if landmarks is None:
        return None
    return check_eye_ear(landmarks, eye_ear_side)
