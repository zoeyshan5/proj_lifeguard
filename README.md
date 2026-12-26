# Lifeguard Head-Direction Monitor

`lifeguard_app.py` is the camera UI. `head_direction.py` is the single source
for yaw conversion, smoothing, and left/center/right classification; it can
also annotate recorded videos from the command line.

Start the app:

```bash
python lifeguard_app.py
```

## How it works

The desktop app is six screens:

1. **Welcome** — Start with Set Pool Distances.
2. **Pool Geometry** — Enter D1, D2, D3 next to a bird’s-eye diagram.
3. **Calibration overview** — Look straight at the pool, then Next.
4. **Calibration** — 5-second measurement (first second ignored).
5. **Calibration Complete** — Shows the offset; Start Monitoring if the
   camera is within 40°, Recalibrate always.
6. **Monitoring** — Mirrored preview, dwell totals, scan warning. Stop
   returns to Calibration Complete.

The script uses MediaPipe Face Landmarker to obtain 478 facial landmarks and a facial transformation matrix. It derives yaw from that matrix and classifies the head direction using a configurable center threshold.

If full-frame landmark detection fails during a sharper head turn, MediaPipe Face Detector locates the face. The script crops that region and retries landmark detection on the crop.

If landmarks exist but the pose matrix is still missing, yaw falls back to
one outer-eye plus ear pair (`check_eye_ear` in `head_direction.py`). After
calibration, the app prefers the side implied by the offset (`left` when
the offset is ≥ 0°, `right` when it is negative) and tries the other side
if that pair is missing. Covering most of the face but leaving one eye and
ear visible can trigger this path. A missing face still returns no yaw.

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

The Pool Geometry screen (`show_thresholds` in `lifeguard_app.py`) is two
columns: a bird’s-eye diagram on the left and D1/D2/D3 text boxes on the
right. `draw_pool_geometry_diagram` draws the picture: water, LEFT / CENTER
/ RIGHT lanes, a chair below the pool, and dimension marks. Water fill is
the texture in `pool_water.png` (a seamless crop of pool water only). The
marks on the picture are:

- `d1`: chair/centerline to the left edge of CENTER
- `d2`: chair/centerline to the right edge of CENTER
- `d3`: chair to the pool edge

The form on the right is separate from those labels. Next: Calibration
parses the three boxes and rejects non-finite or non-positive values.

The three distances use any one consistent unit:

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
timestamp/direction row for every processed frame (including `NO FACE`), and
is batch-appended once per second. Any remaining rows are flushed when the
app closes. The scan check never reads the CSV back.

A scan completes only when the most recent
`WINDOW_DURATION_SECONDS = 15.0` seconds of **face-present** time contain at
least:

- 1.0 second of `LEFT`
- 1.0 second of `CENTER`
- 1.0 second of `RIGHT`

`NO FACE` is a hole. It is still written to the CSV, but it does not add
LEFT/CENTER/RIGHT dwell and does not advance the window clock, so existing
counters stay put until a face is seen again. Waiting with no face cannot
drive the totals to 0/0/0. After a face returns, further face time still
expires old dwell as usual.

The implementation maintains a deque of direction intervals (face-clock
start/end plus LEFT/CENTER/RIGHT) and a three-key running-totals dict. Each
face-to-face update adds only the newly closed interval and removes only
expired intervals from the front of the deque (or trims the oldest chunk if
the cutoff falls inside it); it does not rescan the window or loop over 15
seconds of frames.

Compliance is continuous, with no deadline or reset state:

- after the first complete scan, `SCAN THE POOL NOW` and the “Look more:”
  hint follow the latest window (they stay hidden until that first
  completion);
- they remain visible while any mapped direction has less than the
  configured dwell in the latest window;
- they hide whenever all three mapped direction totals satisfy the
  requirement;
- they appear again on the first face update where required dwell expires.

There is no 30-second timer or “time since last scan” display.
`scan_reminder.py` maps current window compliance to that warning and hint
text. Direction changes play `sounds/left.wav`, `center.wav`, `right.wav`,
or `no_face.wav`. After the first complete scan, a looping
`keep_scanning.wav` plays while the scan warning is showing.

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
- `CALIBRATION_SECONDS`
- `CALIBRATION_WARMUP_SECONDS`
- `CALIBRATION_ANGLE_WARNING_TEXT`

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

`CALIBRATION_SECONDS = 5` asks the lifeguard to “Look straight ahead.” The
first second (`CALIBRATION_WARMUP_SECONDS = 1.0`) is a settling period and is
ignored. Every valid raw-yaw sample from the remaining 4 seconds is averaged.
Brief no-face periods are skipped. If the full sampling period contains no
valid face samples, the app requests a retry instead of silently using a stale
or zero offset.

Calibration Complete always offers Recalibrate (returns to the calibration
overview) so a new shift can measure again. If the averaged raw calibration
offset has absolute magnitude greater than
`MAX_CALIBRATION_HEAD_ANGLE_DEGREES = 40.0`, that page does **not** offer
Start Monitoring. It shows a red warning with the signed offset and the
unsigned magnitude, for example:

```text
Calibration is +41.5°, 41.5° is greater than 40 degrees. Recalibrate and re-adjust the camera.
```

Exactly `+40°` or `-40°` is accepted without that warning and still includes
Start Monitoring above Recalibrate. The offset is not clamped.

If monitoring is reached with an offset still over 40°, the monitoring screen
also shows the persistent `CAMERA ANGLE IS TOO FAR OFF` banner. That banner is
separate from the scan-compliance warning.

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

