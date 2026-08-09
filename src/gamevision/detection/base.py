"""Detector abstraction: a stable interface any detection backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..utils.geometry import BBox, bbox_area, bbox_center


@dataclass(frozen=True)
class Detection:
    """A single object detection in one frame.

    Bounding box is stored as ``(x1, y1, x2, y2)`` in pixel coordinates.
    ``center`` and ``area`` are derived automatically at construction time.
    """

    class_id: int
    class_name: str
    confidence: float
    bounding_box: BBox
    frame_id: int
    timestamp: float
    center: tuple[float, float] | None = None
    area: float | None = None

    def __post_init__(self) -> None:
        if self.center is None:
            object.__setattr__(self, "center", bbox_center(self.bounding_box))
        if self.area is None:
            object.__setattr__(self, "area", bbox_area(self.bounding_box))

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bounding_box": [round(v, 2) for v in self.bounding_box],
            "center": [round(v, 2) for v in self.center],  # type: ignore[union-attr]
            "area": round(self.area, 2),  # type: ignore[arg-type]
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 4),
        }


class Detector(ABC):
    """Abstract detector interface.

    Concrete implementations (YOLODetector, MockDetector, ...) must all
    honor this contract so the rest of the pipeline never depends on a
    specific detection backend.
    """

    def __init__(
        self,
        class_names: list[str] | None = None,
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.50,
    ) -> None:
        self.class_names = class_names or []
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

    @abstractmethod
    def detect(self, frame: np.ndarray, frame_id: int, timestamp: float) -> list[Detection]:
        """Run detection on a single BGR frame and return structured detections."""
        raise NotImplementedError

    def warmup(self) -> None:
        """Optional hook for backends that benefit from a warmup pass."""
        return None
