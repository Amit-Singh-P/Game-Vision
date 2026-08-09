# Architecture

## Pipeline overview

```
Gameplay Video
      |
OpenCV VideoCapture         (pipeline/processor.py: _open_capture)
      |
Frame Extraction             (per-frame read loop)
      |
Preprocessing                (pipeline/processor.py: preprocess stage hook)
      |
Object Detection             (detection/: Detector interface)
      |
Object Tracking              (tracking/: Tracker interface, IoUTracker)
      |
Track Management              (tracking/track.py: Track lifecycle)
      |
Game-State Inference          (game_state/state_engine.py)
      |
Temporal Event Detection      (events/detector.py)
      |
Analytics Engine              (analytics/metrics.py, performance.py)
      |
Visualization / HUD Overlay   (visualization/overlay.py, trajectories.py)
      |
Processed Video + Analytics JSON/CSV
```

## Module boundaries

| Module | Responsibility | Depends on |
|---|---|---|
| `detection` | Turn a raw frame into structured `Detection`s | `utils.geometry` |
| `tracking` | Turn per-frame detections into persistent `Track`s | `detection` |
| `game_state` | Infer a high-level `GameState` from current tracks | `tracking` |
| `events` | Infer `GameEvent`s from track state *transitions* | `tracking`, `utils.config` |
| `analytics` | Accumulate statistics; compute eval metrics; profile performance | `detection`, `tracking` |
| `visualization` | Render HUD, trails, heatmaps | `tracking`, `utils.config` |
| `report` | Assemble a session_report.json/.html | `analytics`, `events` |
| `pipeline` | Orchestrate all of the above per-frame | everything above |
| `utils` | Config loading, logging, device resolution, geometry | (leaf module) |

Each module only depends on modules "above" it in this table (plus
`utils`), which keeps the dependency graph acyclic and each module testable
in isolation -- see `tests/`.

## Why this shape

The pipeline is deliberately staged as separate, single-responsibility
modules rather than one large processing loop, for three reasons:

1. **Swappable backends.** `Detector` and `Tracker` are abstract interfaces.
   Swapping YOLOv8 for a different detector, or the IoU tracker for
   ByteTrack, requires no changes outside those two modules.
2. **Testability without a GPU.** Because detection is behind an interface,
   `MockDetector` lets the entire tracking -> event -> analytics chain be
   unit tested with synthetic, deterministic input (see `tests/`), with no
   dependency on a trained model, GPU, or real video file.
3. **Honest, inspectable event/state logic.** Game-state inference and
   event detection are pure functions of track history, not opaque
   per-frame classifications. This is what makes it possible to explain
   (and test) *why* a given event fired.
