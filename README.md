<<<<<<< HEAD
# Game-Vision
=======
# GameVision

**Real-time gameplay object detection, tracking & event analytics.** GameVision is an end-to-end Python + OpenCV computer vision pipeline that watches gameplay footage, detects and tracks on-screen objects (player, enemies, projectiles, items, powerups), infers high-level game state, and derives a structured timeline of gameplay events -- all backed by measured performance benchmarks and a tested, modular codebase.

## Why This Project

Most "computer vision + games" demos stop at drawing YOLO boxes on a video. That's a five-minute tutorial, not an engineering project. The actual hard problems in real-time video analytics are downstream of detection: keeping a stable identity on an object across frames despite detector noise, turning raw per-frame boxes into meaningful temporal events without hallucinating them from single-frame glitches, measuring real pipeline throughput instead of quoting a model's benchmark card, and doing all of this in a codebase someone else could extend without archaeology. GameVision exists to demonstrate exactly that: detection is the easy 10%; tracking, temporal reasoning, and honest measurement are the other 90%.

## Architecture

```
Gameplay Video
      |
OpenCV Capture
      |
Frame Processing
      |
YOLO Detection
      |
Multi-Object Tracking
      |
Game-State Inference
      |
Event Detection
      |
Analytics
      |
OpenCV HUD
      |
Processed Video
```

See [`docs/architecture.md`](docs/architecture.md) for the full module-by-module breakdown.

## Features

- **Pluggable object detector** behind a clean `Detector` interface (`YOLODetector` for real inference, `MockDetector` for GPU-free deterministic testing).
- **Persistent multi-object tracking** via a transparent, fully-tested IoU + Hungarian-algorithm tracker with track confirmation and stale-track expiry.
- **Smoothed motion analysis**: per-track velocity, acceleration, direction, computed from temporal history with exponential smoothing, not single-frame deltas.
- **Deterministic game-state inference** (`MENU` / `PLAYING` / `PAUSED` / `GAME_OVER` / `UNKNOWN`) with multi-frame confirmation to suppress flicker.
- **Temporal event detection**: `PLAYER_SPAWN`, `ENEMY_SPAWN`, `ENEMY_DESTROYED`, `PLAYER_HIT`, `PROJECTILE_FIRED`, `ITEM_COLLECTED`, `POWERUP_APPEARED`, `POWERUP_COLLECTED`, `GAME_STARTED`, `GAME_OVER`, `OBJECT_ENTERED_REGION`, `OBJECT_EXITED_REGION` -- every one derived from track state *transitions*, never a single frame.
- **Analytics engine**: detection/tracking statistics, event counts, confidence stats, and Precision/Recall/F1 -- computed only when real ground-truth annotations are supplied, never fabricated.
- **Real, measured performance profiling**: per-stage (capture/preprocess/inference/tracking/rendering) timing and effective FPS, exposed via `benchmark` and as a live HUD overlay.
- **Professional OpenCV HUD**: color-coded class boxes, track IDs, confidence, live state/FPS/track-count panel, fading trajectory trails, optional velocity vectors and raw-detection debug overlay.
- **ROI region events**, a **player-movement heatmap**, and a **JSON + HTML session report** with an embedded event-count chart.
- **CLI** with `process` / `benchmark` / `validate` subcommands, frame skipping, JSON/CSV export, and graceful, specific error handling for every failure mode in section 16 of the spec (missing file, corrupt video, missing model, invalid config, empty frames, writer failure, ...).
- **37 passing unit tests** covering detection parsing, IoU matching, track persistence/confirmation/deletion, velocity estimation, every event type, every game-state transition, analytics math, and config validation -- all running with zero GPU, zero trained model, and zero real video file required.

## Tech Stack

| Technology | Why |
|---|---|
| **Python 3.11+** | Modern typing (`X \| None`), dataclasses, broad ML ecosystem support. |
| **OpenCV** | Video I/O, drawing primitives, the de facto standard for real-time CV pipelines. |
| **NumPy** | Frame arrays and vectorized geometry. |
| **PyTorch + Ultralytics YOLO** | State-of-the-art, well-maintained real-time object detection with a simple Python API and native CUDA/MPS support. |
| **SciPy** | Hungarian-algorithm optimal assignment (`linear_sum_assignment`) for tracker matching, with a documented greedy fallback if unavailable. |
| **pandas** | Tabular analytics manipulation (CSV export path). |
| **Matplotlib** | Headless heatmap and session-report chart rendering. |
| **PyYAML** | Human-editable, game-agnostic configuration. |
| **tqdm** | Progress feedback for longer offline batch runs. |
| **loguru / stdlib logging** | Structured, leveled logging (falls back to stdlib `logging` if `loguru` isn't installed, so core functionality never hard-depends on it). |
| **psutil** | Optional system resource reporting for deeper performance investigation. |
| **pytest** | Deterministic, GPU-free unit testing via dependency-injected `MockDetector`. |

## Installation

```bash
git clone <this-repo>
cd gamevision
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .          # installs the `gamevision` CLI entrypoint
```

To use the real detector, download a pretrained YOLO checkpoint into `models/`:

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"   # downloads to the current dir
mv yolov8n.pt models/
```

(Or point `--model` / `configs/game_config.yaml`'s `detection.model_path` at any YOLO-compatible `.pt` file you already have.)

## Usage

```bash
# Full pipeline on your own footage, with all exports:
python -m gamevision process \
    --input data/input/gameplay.mp4 \
    --output outputs/processed.mp4 \
    --config configs/game_config.yaml \
    --save-json --save-csv --save-report --save-heatmap

# Live preview + debug overlays (raw detections, velocity vectors):
python -m gamevision process --input data/input/gameplay.mp4 --display --debug

# Measure real pipeline performance:
python -m gamevision benchmark --input data/input/gameplay.mp4

# Sanity-check a config (and optionally an input file) before a long run:
python -m gamevision validate --config configs/game_config.yaml --input data/input/gameplay.mp4
```

Full CLI flag reference: `--input`, `--output`, `--config`, `--model`, `--confidence`, `--device`, `--display`, `--debug`, `--save-json`, `--save-csv`, `--save-report`, `--save-heatmap`, `--max-frames`, `--skip-frames`, `--mock`.

### No gameplay footage handy?

```bash
python scripts/run_demo.py
```

This generates a small synthetic clip (`data/sample/synthetic_demo.mp4` -- simple moving colored rectangles standing in for a player/enemy/powerup, **not** real or copyrighted gameplay footage), replays a matching ground-truth detection script through `MockDetector`, and runs the *entire* pipeline end-to-end in a few seconds, writing every output artifact to `outputs/`. This is the fastest way to see the whole system work without downloading anything.

To use your own footage with the real detector, just drop an `.mp4`/`.avi`/`.mov`/`.mkv` file anywhere and point `--input` at it -- see [`docs/architecture.md`](docs/architecture.md) and the **Limitations** section below for what a generic pretrained model will and won't recognize in it.

## Configuration

`configs/game_config.yaml` drives everything game-specific -- **no pipeline code changes are needed to support a new game**, only a new config file:

```yaml
game:
  name: demo_game
classes:
  player:
    enabled: true
  enemy:
    enabled: true
detection:
  confidence_threshold: 0.40
  iou_threshold: 0.50
tracking:
  max_age: 30
  min_hits: 3
```

See [`docs/architecture.md`](docs/architecture.md) for the full schema (`game_state` thresholds, optional `regions:` for ROI events) and `src/gamevision/utils/config.py` for validation rules -- malformed configs fail fast with a specific `ConfigError`, not a cryptic downstream `KeyError`.

## Detection

Detailed in [`docs/detection.md`](docs/detection.md). Summary: a `Detector` abstract interface, backed by `YOLODetector` (Ultralytics, lazy-imported so the rest of the package works without `torch`/`ultralytics` installed) or `MockDetector` (scripted, deterministic, used throughout the test suite). Device selection (`cuda`/`mps`/`cpu`) is auto-resolved at runtime and never hardcoded.

## Tracking

Detailed in [`docs/tracking.md`](docs/tracking.md). Summary: a transparent, from-scratch IoU tracker using the Hungarian algorithm for optimal per-frame assignment, class-restricted matching, `min_hits`-gated track confirmation, and `max_age`-gated track expiry -- deliberately simple and fully unit-tested rather than opaque.

## Event Detection

Detailed in [`docs/event_detection.md`](docs/event_detection.md). Summary: every event is derived from a *transition* in the confirmed-track set between frames (a track becoming confirmed, or a previously-confirmed track disappearing), which inherits the tracker's own multi-frame hysteresis instead of re-deriving temporal confirmation ad hoc. `PLAYER_HIT` uses debounced bounding-box overlap; region events use polygon crossing.

## Performance

Detailed in [`docs/benchmarking.md`](docs/benchmarking.md). Every pipeline stage (capture, preprocess, inference, tracking, rendering) is individually timed via `PerformanceProfiler`, surfaced live in the HUD (`FPS`, `INFERENCE: Xms`) and in `benchmark` output. Numbers are always measured from the actual run, never hardcoded or looked up.

## Testing

```bash
python -m pytest
```

37 tests across `tests/test_detection.py`, `tests/test_tracking.py`,
`tests/test_events.py`, `tests/test_game_state.py`, `tests/test_metrics.py`
-- covering detection parsing, IoU math, tracker matching/persistence/
confirmation/deletion, velocity estimation, every event type (spawn,
destroy, hit + debounce, game-started, game-over, region enter/exit), every
game-state transition (including confirmation-frame gating), analytics
math, Precision/Recall/F1 evaluation, and config validation. All tests run
against synthetic data via `MockDetector` and hand-constructed `Track`
objects -- no GPU, trained model, or video file required.

## Benchmarking

```bash
python -m gamevision benchmark --input data/input/gameplay.mp4
```

```
========================================
GameVision Benchmark
========================================
Video FPS:          30.0
Resolution:         320x240
Frames:             150

Detection:
Average inference: 12.4 ms

Pipeline:
Average processing: 18.9 ms

Effective FPS:     52.91

Device:
cpu
========================================
```

(Sample output shown for illustration; run it yourself -- see
[`docs/benchmarking.md`](docs/benchmarking.md) for what's measured and
how `--skip-frames` trades accuracy for throughput.)

## Limitations

- **Generic pretrained weights don't know game-specific classes.** `yolov8n.pt` (COCO) has no concept of "enemy" or "powerup" -- see [`training/README.md`](training/README.md) for the fine-tuning workflow required for reliable game-specific detection on real footage.
- **The IoU tracker has no appearance model.** Identity swaps are possible under heavy occlusion of same-class objects (documented in [`docs/tracking.md`](docs/tracking.md)).
- **`ITEM_COLLECTED` / `POWERUP_COLLECTED` / `PLAYER_HIT` are heuristics**, not ground-truth game-logic readouts (no HUD/score parsing exists) -- documented explicitly in [`docs/event_detection.md`](docs/event_detection.md) rather than presented as certain.
- **No accuracy numbers are claimed anywhere** in this repo unless computed by `analytics.metrics.evaluate_against_ground_truth` against real labeled data you supply; the bundled demo has no such labels because it uses synthetic, not real, footage.
- **Real-time performance depends on hardware and the chosen YOLO variant** (`yolov8n` vs. larger variants trade accuracy for speed); no single FPS number is universally true.

## Future Improvements

- DeepSORT / ByteTrack adapter behind the existing `Tracker` interface for appearance-based re-identification under occlusion.
- Custom game-specific YOLO training on a real annotated dataset (infrastructure already in `training/`).
- ONNX/TensorRT export for lower-latency inference.
- Optical flow as a cheap motion signal to fill gaps between detections at high `--skip-frames` values.
- Transformer-based detection (e.g. RT-DETR) as an alternate `Detector` backend.
- Learned event classification (replacing some heuristics in `docs/event_detection.md` with a small classifier trained on labeled event data) once such data exists.
- Multi-camera / multi-stream support in `pipeline/processor.py`.

## Repository Structure

```
gamevision/
├── README.md, LICENSE, requirements.txt, pyproject.toml, .gitignore
├── configs/game_config.yaml
├── data/{input,sample}/           # your footage goes in input/; sample/ holds generated demo clips
├── models/                        # YOLO weights (.pt) go here, gitignored
├── outputs/                       # all generated artifacts land here
├── src/gamevision/
│   ├── main.py, __main__.py
│   ├── detection/    (base.py, yolo_detector.py, mock_detector.py)
│   ├── tracking/      (base.py, track.py, iou_tracker.py)
│   ├── events/         (event.py, detector.py)
│   ├── game_state/      (state_engine.py)
│   ├── analytics/        (metrics.py, event_metrics.py, performance.py)
│   ├── visualization/     (overlay.py, trajectories.py, heatmap.py)
│   ├── report/             (session_report.py)
│   ├── regions/              (roi.py)
│   ├── pipeline/               (processor.py)
│   └── utils/                    (config.py, logger.py, device.py, geometry.py)
├── tests/                      # 37 unit tests, see "Testing" above
├── scripts/  (run_demo.py, benchmark.py, generate_synthetic_video.py)
├── training/   (dataset.yaml, train.py, README.md)
└── docs/         (architecture.md, detection.md, tracking.md, event_detection.md, benchmarking.md, contributing.md)
```
>>>>>>> 918ac87 (first commit)
