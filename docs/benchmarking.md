# Benchmarking

## Running a benchmark

```bash
python -m gamevision benchmark --input data/sample/synthetic_demo.mp4 --config configs/game_config.yaml
```

Or, against real footage with a real model:

```bash
python -m gamevision benchmark --input gameplay.mp4 --model models/yolov8n.pt --device auto
```

## What is measured

`analytics/performance.py`'s `PerformanceProfiler` wraps each pipeline
stage in a `with profiler.stage("name"):` context manager and accumulates
wall-clock time per stage across every processed frame:

- `capture` -- `cv2.VideoCapture.read()`
- `preprocess` -- frame preparation before inference
- `inference` -- `Detector.detect()`
- `tracking` -- `Tracker.update()`
- `rendering` -- HUD/trajectory/region drawing (only when writing output or
  displaying a preview window)

`PerformanceSummary.effective_fps` is `1000 / avg_total_frame_ms`, i.e. the
actual achieved processing throughput, not the source video's frame rate.

## No fabricated numbers

Every value in benchmark output is measured from the actual run that just
executed -- there is no lookup table or hardcoded "expected" performance.
Re-running the same benchmark on different hardware, or with `--mock`
instead of a real model, will (correctly) produce very different numbers,
since `--mock` skips real inference entirely and is only useful for
measuring the tracking/event/rendering stages in isolation.

## Interpreting `--skip-frames`

`--skip-frames N` processes every `(N+1)`-th frame while preserving each
processed frame's true timestamp (`frame_id / video_fps`), rather than
pretending skipped frames didn't exist. This trades detection frequency
(and therefore tracking/event granularity) for throughput -- a fast-moving
projectile might be missed entirely between two processed frames at high
skip values. Benchmark with and without `--skip-frames` to see the
FPS/accuracy trade-off for your footage.
