"""Deterministic, scripted detector used for tests and offline development.

MockDetector never touches a real model. It replays a caller-supplied
schedule of detections keyed by frame_id, which makes it possible to unit
test tracking, event detection, and analytics without a GPU, a trained
model, or real video data.
"""

from __future__ import annotations

import numpy as np

from .base import Detection, Detector


class MockDetector(Detector):
    """Replays a fixed script of detections, one list per frame_id.

    Example:
        script = {
            0: [("player", 0.95, (100, 100, 150, 200))],
            1: [("player", 0.94, (102, 100, 152, 200))],
        }
        detector = MockDetector(script=script, class_names=["player"])
    """

    def __init__(
        self,
        script: dict[int, list[tuple[str, float, tuple[float, float, float, float]]]] | None = None,
        class_names: list[str] | None = None,
        confidence_threshold: float = 0.0,
        iou_threshold: float = 0.50,
    ) -> None:
        super().__init__(class_names=class_names, confidence_threshold=confidence_threshold, iou_threshold=iou_threshold)
        self.script = script or {}
        self._name_to_id = {name: idx for idx, name in enumerate(self.class_names)}

    def detect(self, frame: np.ndarray, frame_id: int, timestamp: float) -> list[Detection]:
        entries = self.script.get(frame_id, [])
        detections: list[Detection] = []
        for class_name, confidence, box in entries:
            if confidence < self.confidence_threshold:
                continue
            class_id = self._name_to_id.get(class_name, -1)
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bounding_box=box,
                    frame_id=frame_id,
                    timestamp=timestamp,
                )
            )
        return detections
