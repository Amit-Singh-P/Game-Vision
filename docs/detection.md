# Detection

## Interface

`detection/base.py` defines the `Detector` abstract base class:

```python
class Detector(ABC):
    def detect(self, frame: np.ndarray, frame_id: int, timestamp: float) -> list[Detection]: ...
    def warmup(self) -> None: ...
```

Every detection returned is a frozen `Detection` dataclass with:
`class_id`, `class_name`, `confidence`, `bounding_box`, `center` (derived),
`area` (derived), `frame_id`, `timestamp`.

## Implementations

- **`YOLODetector`** (`detection/yolo_detector.py`): wraps an Ultralytics
  YOLO model. `ultralytics`/`torch` are imported lazily inside
  `__init__`, so importing `gamevision.detection` never requires those
  heavyweight packages to be installed -- only actually constructing a
  `YOLODetector` does. Detections are filtered against the class allow-list
  from `game_config.yaml`, so COCO classes irrelevant to the configured
  game (e.g. "toothbrush") are silently dropped rather than surfaced as
  gameplay objects.

- **`MockDetector`** (`detection/mock_detector.py`): replays a
  caller-supplied `{frame_id: [(class_name, confidence, bbox), ...]}`
  script. Used throughout `tests/` and in `scripts/run_demo.py` so the full
  pipeline can be exercised deterministically without a model or GPU.

## Device selection

`utils/device.py` resolves `"auto"` to CUDA -> MPS -> CPU by probing
`torch.cuda.is_available()` / `torch.backends.mps.is_available()` at
runtime. CUDA is never hardcoded, and an explicit `--device cuda`/`--device
mps` request raises a clear error if that backend isn't actually available
rather than silently falling back.

## Configurable thresholds

`detection.confidence_threshold` and `detection.iou_threshold` in
`game_config.yaml` (or `--confidence` on the CLI) are passed straight
through to the YOLO model's `predict()` call, so NMS behavior matches
Ultralytics' own semantics.

## Limitation: generic weights vs. game-specific objects

The bundled default configuration expects `models/yolov8n.pt`, a
COCO-pretrained checkpoint. COCO does not contain classes like "enemy" or
"powerup" -- reliable game-specific detection requires fine-tuning on
annotated gameplay footage. See `training/README.md` for that workflow.
This is documented honestly rather than glossed over: running the demo
against arbitrary gameplay footage with stock weights will only detect
whatever COCO classes happen to visually resemble on-screen objects (e.g. a
humanoid player character might trigger the "person" class).
