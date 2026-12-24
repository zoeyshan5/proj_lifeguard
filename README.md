# Lifeguard Head-Direction Monitor

`lifeguard_app.py` is the camera UI. `head_direction.py` is the single source
for yaw conversion, smoothing, and left/center/right classification; it can
also annotate recorded videos from the command line.

Start the app:

```bash
python lifeguard_app.py
```

## How it works

The script uses MediaPipe Face Landmarker to obtain 478 facial landmarks and a facial transformation matrix. It derives yaw from that matrix and classifies the head direction using a configurable center threshold.

If full-frame landmark detection fails during a sharper head turn, MediaPipe Face Detector locates the face. The script crops that region and retries landmark detection on the crop.

To reduce frame-to-frame jitter, yaw is averaged over the five most recent
detections. A missing face clears this history, so an old frame or direction
is never reused.

### Direction sign and mirrored labels

Analysis always uses the original, unmirrored camera frame. Only the app's
display preview is mirrored. Although horizontal movement in the unmirrored
image looks reversed from the subject's viewpoint, the MediaPipe
transformation yaw sign was verified directly against physical turns:

```text
physical yaw = current raw camera yaw - averaged calibration raw yaw
```

Negative internal yaw classifies as raw `LEFT`; positive internal yaw
classifies as raw `RIGHT`. This analysis sign was checked against `left.MOV`
and `right.MOV`.

After classification, the app explicitly maps the label to what the user sees:

- with `MIRROR_PREVIEW = True`, raw `LEFT` becomes visible `RIGHT` and raw
  `RIGHT` becomes visible `LEFT`;
- with `MIRROR_PREVIEW = False`, labels are unchanged;
- `CENTER` and `NO FACE` are always unchanged.

The mapped direction is used consistently by the UI, CSV, and rolling window.
Mirroring never changes raw yaw or the asymmetric angle thresholds.

### Pool distances and boundary angles

The app requests three positive distances in any one consistent unit:

- `D1`: horizontal distance from divider 1 to the centerline
- `D2`: horizontal distance from divider 2 to the centerline
- `D3`: perpendicular distance from the chair to the pool edge

It computes asymmetric center buffers:

```text
left magnitude  = min(degrees(atan(D1 / D3)), MAX_CENTER_ANGLE_DEGREES)
right magnitude = min(degrees(atan(D2 / D3)), MAX_CENTER_ANGLE_DEGREES)
left boundary   = -left magnitude
right boundary  = +right magnitude
```

Physical yaw at or beyond the negative boundary is `left`; yaw at or beyond
the positive boundary is `right`; values strictly between them are `center`.
All distances must be finite and greater than zero. Capping each side
independently at `MAX_CENTER_ANGLE_DEGREES` prevents a large
divider/chair ratio from making LEFT or RIGHT unreachable while retaining
asymmetric D1/D2 geometry.

### Rolling scan completion and CSV log

`face_direction_log.py` owns both `face_dir_log.csv` and the rolling scan
window. The file is truncated once when the app starts, receives one
timestamp/direction row for every processed frame, and is batch-appended once
per second. Any remaining rows are flushed when the app closes.

A scan completes only when the most recent 5 seconds contain at least:

- 1.0 second of `LEFT`
- 1.0 second of `CENTER`
- 1.0 second of `RIGHT`

The implementation maintains a deque of direction intervals and running dwell
totals. Each update adds only the newly closed interval and removes only
expired intervals; it does not rescan the window.

Compliance is continuous, with no deadline or reset state:

- the scan warning is visible immediately when monitoring starts;
- it remains visible while any mapped direction has less than the configured
  dwell in the latest window;
- it hides whenever all three mapped direction totals satisfy the requirement;
- it appears again on the first update where required dwell expires.

There is no 30-second timer, “time since last scan” display, or one-shot beep.
`scan_reminder.py` now only maps current window compliance to warning text.

The original camera frame and resolution are preserved for analysis. Preview
updates run independently and mirror only a display copy. Analysis may be
throttled with `PROCESSING_FPS` without slowing the preview.

Named configuration constants are:

- `WINDOW_DURATION_SECONDS`
- `REQUIRED_DIRECTION_DWELL_SECONDS`
- `CSV_FLUSH_INTERVAL_SECONDS`
- `FACE_DIRECTION_LOG_PATH`
- `PREVIEW_FPS`
- `PROCESSING_FPS` (`None` analyzes every preview frame)
- `MAX_CENTER_ANGLE_DEGREES`
- `MIRROR_PREVIEW`
- `MAX_CALIBRATION_HEAD_ANGLE_DEGREES`

### Live-loop profiling

Low-overhead profiling is enabled by `PROFILING_ENABLED` and samples only the
first `PROFILING_DURATION_SECONDS = 10.0` seconds of each monitoring session.
It uses `time.perf_counter()` around these independently named stages:

- frame capture
- head-direction/MediaPipe analysis
- sliding-window and CSV update
- preview conversion/rendering
- UI/state update
- total loop

Only running totals and sample counts are retained. Nothing is printed per
frame. When the 10-second window ends, the terminal receives one summary with
each stage's sample count and average milliseconds, followed by total-loop
average and processing-throughput FPS. Analysis and window/CSV stages use
their own lower-cadence sample counts rather than the preview-loop count. If
monitoring is stopped early or the app closes, the partial summary prints once.
Set `PROFILING_ENABLED = False` in `loop_profiler.py` to disable collection.

### Calibration

The 10-second calibration asks the lifeguard to “Look straight ahead.” The
first second is a settling period and is ignored. Every valid raw-yaw sample
from the remaining 9 seconds is averaged. Brief no-face periods are skipped.
If the full sampling period contains no valid face samples, the app requests a
retry instead of silently using a stale or zero offset.

If the averaged raw calibration offset has absolute magnitude greater than
`MAX_CALIBRATION_HEAD_ANGLE_DEGREES = 40.0`, the monitoring screen displays a
large persistent camera-angle warning. The stored 0-degree offset is then
clamped to `±40°` (sign kept) so Calibration Complete and monitoring use the
capped value. Exactly `+40°` or `-40°` is accepted without warning. This
warning is separate from the scan-compliance warning and does not block
monitoring.

## Requirements

- Python 3.10 or newer


Python packages:

- `mediapipe`
- `numpy`
- `opencv-python`
- `Pillow`

Use the project environment when available:

```bash
source .venv/bin/activate
```

## Usage

Process the default video, `Input_data/left.MOV`:

```bash
python head_direction.py
```

Process a specific video:

```bash
python head_direction.py Input_data/ex1.MOV
```

Choose the output path:

```bash
python head_direction.py Input_data/ex1.MOV \
  --output Output_data/ex1_annotated.mp4
```

Change the center threshold:

```bash
python head_direction.py Input_data/ex1.MOV --threshold 12
```

The threshold is measured in physical degrees. With `--threshold 12`,
physical yaw between `-12°` and `+12°` is classified as `center`.

Use asymmetric buffers and a calibration offset:

```bash
python head_direction.py Input_data/ex1.MOV \
  --yaw-offset -8.5 --left-threshold 14 --right-threshold 20
```

View all command-line options:

```bash
python head_direction.py --help
```

## Output

Unless `--output` is supplied, the result is written to:

```text
Output_data/<input-name>_head_direction.mp4
```

Each output frame contains:

- facial contour landmarks
- a marker on the nose
- the classified direction
- the smoothed yaw angle

After processing, the terminal displays the total number of frames, counts for each direction, and the output path.

For recorded video, `--yaw-offset` is the raw camera yaw measured while the
subject looks straight ahead. The default is `0°`. `--left-threshold` and
`--right-threshold` override the symmetric `--threshold` independently.

## Tests

Run syntax and unit checks:

```bash
python -m py_compile \
  lifeguard_app.py head_direction.py face_direction_log.py loop_profiler.py
python -m unittest -v
```

Run the non-camera Tkinter screen smoke test on a desktop with the required
packages and a display:

```bash
python lifeguard_app.py --smoke-test
```

## Models

On the first run, the script downloads:

- `models/face_landmarker.task`
- `models/blaze_face_full_range.tflite`

Later runs reuse the downloaded files.

