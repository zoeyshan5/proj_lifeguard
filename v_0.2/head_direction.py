#!/usr/bin/env python3
"""Read video, estimate head yaw, and label the lifeguard's direction.

MediaPipe Face Landmarker returns 478 landmarks per face. Raw yaw comes from
the face's 4x4 pose matrix. Frames are analyzed unmirrored. The MediaPipe
transformation yaw sign was verified against recorded physical turns:

  physical yaw = raw camera yaw - calibration yaw offset

Negative physical yaw is the lifeguard's left; positive physical yaw is the
lifeguard's right. This sign is verified by the recorded ``left.MOV`` and
``right.MOV`` turns. The preview may be mirrored for familiarity, but the
analysis and labels must not be mirrored.

On this low-angle clip the full-frame landmarker drops the face during
sharper turns. When that happens, a MediaPipe face detector crops the
face and the landmarker runs again on that crop.

Example:
  python head_direction.py Input_data/jw_ex1.MOV
"""

from __future__ import annotations

import argparse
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
    from mediapipe.tasks.python.components.containers.landmark import (
        NormalizedLandmark,
    )
    from mediapipe.tasks.python.vision import drawing_utils
    from mediapipe.tasks.python.vision.face_landmarker import (
        FaceLandmarksConnections,
    )
except ImportError as exc:  # Pure direction/geometry helpers remain testable.
    cv2 = None
    mp = None
    np = None
    NormalizedLandmark = None
    drawing_utils = None
    FaceLandmarksConnections = None
    VISION_IMPORT_ERROR = exc
else:
    VISION_IMPORT_ERROR = None

ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = ROOT / "Input_data" / "left.MOV"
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
# from pool geometry; these defaults keep the recorded-video CLI useful.
DEFAULT_CENTER_DEGREES = 10.0
CROP_PADDING = 0.45

DIRECTION_BGR = {
    "left": (255, 120, 40),
    "center": (40, 180, 60),
    "right": (40, 140, 255),
    "no face": (160, 160, 160),
}


def require_vision_dependencies() -> None:
    if VISION_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Video processing requires opencv-python, mediapipe, and numpy."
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


def _to_full_frame(landmarks, origin_x: int, origin_y: int, crop_shape, frame_shape):
    crop_height, crop_width = crop_shape[:2]
    frame_height, frame_width = frame_shape[:2]
    mapped = []
    for point in landmarks:
        mapped.append(
            NormalizedLandmark(
                x=(origin_x + point.x * crop_width) / frame_width,
                y=(origin_y + point.y * crop_height) / frame_height,
                z=point.z,
                visibility=point.visibility,
                presence=point.presence,
            )
        )
    return mapped


def detect_head(frame, timestamp_ms, video_landmarker, image_landmarker, detector):
    """Return (landmarks in full-frame coordinates, yaw degrees) or (None, None)."""
    result = video_landmarker.detect_for_video(_image(frame), timestamp_ms)
    landmarks = result.face_landmarks[0] if result.face_landmarks else None
    matrix = result.facial_transformation_matrixes[0] if landmarks else None

    if landmarks is None:
        detected = detector.detect(_image(frame))
        if detected.detections:
            cropped = _padded_crop(frame, detected.detections[0])
            if cropped is not None:
                crop, origin_x, origin_y = cropped
                crop_result = image_landmarker.detect(_image(crop))
                if crop_result.face_landmarks:
                    landmarks = _to_full_frame(
                        crop_result.face_landmarks[0],
                        origin_x,
                        origin_y,
                        crop.shape,
                        frame.shape,
                    )
                    matrix = crop_result.facial_transformation_matrixes[0]

    if landmarks is None or matrix is None:
        return None, None
    return landmarks, yaw_degrees_from_matrix(matrix)


def draw_overlay(frame, landmarks, direction: str, yaw_degrees: float | None) -> None:
    if landmarks is not None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        drawing_utils.draw_landmarks(
            rgb,
            landmarks,
            FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=drawing_utils.DrawingSpec(
                color=(80, 220, 255), thickness=1, circle_radius=1
            ),
            connection_drawing_spec=drawing_utils.DrawingSpec(
                color=(80, 220, 255), thickness=1, circle_radius=1
            ),
        )
        frame[:] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        nose = landmarks[1]
        center = (int(nose.x * frame.shape[1]), int(nose.y * frame.shape[0]))
        cv2.circle(frame, center, 5, DIRECTION_BGR[direction], -1)

    label = direction if yaw_degrees is None else f"{direction}   yaw {yaw_degrees:+.0f} deg"
    color = DIRECTION_BGR[direction]
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 64), (20, 20, 20), -1)
    cv2.putText(frame, label, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)


def process_video(
    video_path: Path,
    output_path: Path,
    *,
    calibration_yaw_offset: float = 0.0,
    left_center_degrees: float = DEFAULT_CENTER_DEGREES,
    right_center_degrees: float = DEFAULT_CENTER_DEGREES,
) -> None:
    require_vision_dependencies()
    ensure_model(LANDMARKER_PATH, LANDMARKER_URL)
    ensure_model(DETECTOR_PATH, DETECTOR_URL)

    base = dict(
        num_faces=1,
        min_face_detection_confidence=0.15,
        min_face_presence_confidence=0.15,
        min_tracking_confidence=0.15,
        output_facial_transformation_matrixes=True,
    )
    video_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            **base,
        )
    )
    image_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            **base,
        )
    )
    detector = mp.tasks.vision.FaceDetector.create_from_options(
        mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(DETECTOR_PATH)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=0.3,
        )
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    counts = {"left": 0, "center": 0, "right": 0, "no face": 0}
    estimator = HeadDirectionEstimator(
        calibration_yaw_offset=calibration_yaw_offset,
        left_center_degrees=left_center_degrees,
        right_center_degrees=right_center_degrees,
    )
    frame_index = 0
    last_timestamp = -1

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        timestamp_ms = int(round(frame_index * 1000.0 / fps))
        if timestamp_ms <= last_timestamp:
            timestamp_ms = last_timestamp + 1
        last_timestamp = timestamp_ms

        landmarks, yaw = detect_head(
            frame, timestamp_ms, video_landmarker, image_landmarker, detector
        )
        shown_yaw, direction = estimator.update(yaw)
        counts[direction] += 1
        draw_overlay(frame, landmarks, direction, shown_yaw)
        writer.write(frame)
        frame_index += 1

    capture.release()
    writer.release()
    video_landmarker.close()
    image_landmarker.close()
    detector.close()

    total = sum(counts.values())
    print(f"Frames: {total}")
    for name in ("left", "center", "right", "no face"):
        print(f"  {name:8} {counts[name]:4d}")
    print(f"Wrote {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "video",
        nargs="?",
        default=str(DEFAULT_VIDEO),
        help=f"recorded video (default: {DEFAULT_VIDEO.name})",
    )
    parser.add_argument("-o", "--output", help="annotated video path")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CENTER_DEGREES,
        help="fallback symmetric physical center buffer in degrees (default: 10)",
    )
    parser.add_argument(
        "--left-threshold",
        type=float,
        help="physical left center-buffer magnitude (overrides --threshold)",
    )
    parser.add_argument(
        "--right-threshold",
        type=float,
        help="physical right center-buffer magnitude (overrides --threshold)",
    )
    parser.add_argument(
        "--yaw-offset",
        type=float,
        default=0.0,
        help="raw yaw measured while looking straight ahead (default: 0)",
    )
    args = parser.parse_args()
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        output_path = ROOT / "Output_data" / f"{video_path.stem}_head_direction.mp4"
    left_threshold = (
        args.left_threshold if args.left_threshold is not None else args.threshold
    )
    right_threshold = (
        args.right_threshold if args.right_threshold is not None else args.threshold
    )
    try:
        process_video(
            video_path,
            output_path,
            calibration_yaw_offset=args.yaw_offset,
            left_center_degrees=left_threshold,
            right_center_degrees=right_threshold,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
