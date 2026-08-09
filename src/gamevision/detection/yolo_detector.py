"""Ultralytics YOLO-backed implementation of the Detector interface.

Imports of ``ultralytics``/``torch`` are deferred to construction time so
that the rest of GameVision (tracking, events, analytics, tests) can be
imported and exercised in environments where those heavyweight, GPU-aware
dependencies are not installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils.device import resolve_device
from ..utils.logger import get_logger
from .base import Detection, Detector

logger = get_logger()


class ModelLoadError(RuntimeError):
    """Raised when the underlying YOLO model cannot be loaded."""


class YOLODetector(Detector):
    """Object detector backed by an Ultralytics YOLO model.

    The returned class list is *always* driven by the model's own class
    names filtered against the caller-supplied ``class_names`` allow-list
    (from game_config.yaml), so unrelated COCO classes are dropped rather
    than silently displayed as gameplay objects.
    """

    def __init__(
        self,
        model_path: str,
        class_names: list[str] | None = None,
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.50,
        input_resolution: int = 640,
        device: str = "auto",
    ) -> None:
        super().__init__(class_names=class_names, confidence_threshold=confidence_threshold, iou_threshold=iou_threshold)

        model_file = Path(model_path)
        if not model_file.exists():
            raise ModelLoadError(
                f"YOLO model weights not found at '{model_path}'. "
                "Download a pretrained model (e.g. yolov8n.pt) into the models/ "
                "directory, or point --model at a valid weights file."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError(
                "The 'ultralytics' package is required for YOLODetector. "
                "Install it with `pip install ultralytics` or use MockDetector for testing."
            ) from exc

        self.input_resolution = input_resolution
        self.device = resolve_device(device)

        try:
            self.model = YOLO(str(model_file))
            self.model.to(self.device)
        except Exception as exc:  # noqa: BLE001 - surface as a clear domain error
            raise ModelLoadError(f"Failed to load YOLO model from '{model_path}': {exc}") from exc

        self._model_class_names: dict[int, str] = self.model.names
        self._allowed_names = set(self.class_names) if self.class_names else None

        logger.info(f"Loaded YOLO model: {model_file.name}")
        logger.info(f"Device selected: {self.device}")

    def warmup(self) -> None:
        dummy = np.zeros((self.input_resolution, self.input_resolution, 3), dtype=np.uint8)
        try:
            self.model.predict(
                dummy,
                verbose=False,
                device=self.device,
                imgsz=self.input_resolution,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Model warmup failed (non-fatal): {exc}")

    def detect(self, frame: np.ndarray, frame_id: int, timestamp: float) -> list[Detection]:
        if frame is None or frame.size == 0:
            raise ValueError(f"Received an empty frame at frame_id={frame_id}.")

        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_resolution,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections

        for box in boxes:
            class_id = int(box.cls.item())
            class_name = self._model_class_names.get(class_id, str(class_id))

            if self._allowed_names is not None and class_name not in self._allowed_names:
                continue

            confidence = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bounding_box=(x1, y1, x2, y2),
                    frame_id=frame_id,
                    timestamp=timestamp,
                )
            )

        return detections
