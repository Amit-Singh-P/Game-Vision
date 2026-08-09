"""Tracker abstraction so the pipeline is agnostic to the matching algorithm."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..detection.base import Detection
from .track import Track


class Tracker(ABC):
    """Abstract multi-object tracker.

    A concrete Tracker consumes per-frame detections and returns the full
    current set of tracks (active and recently-lost), assigning stable
    ``track_id`` values across frames.
    """

    @abstractmethod
    def update(self, detections: list[Detection], frame_id: int, timestamp: float) -> list[Track]:
        """Advance the tracker by one frame and return the current tracks."""
        raise NotImplementedError

    @abstractmethod
    def get_active_tracks(self) -> list[Track]:
        """Return only tracks currently considered active (not stale)."""
        raise NotImplementedError
