"""Transparent IoU-based multi-object tracker.

Algorithm (per frame):
  1. Compute an IoU cost matrix between all active/recently-lost tracks and
     the current frame's detections, restricted to matching class names.
  2. Solve the assignment problem (Hungarian algorithm via
     ``scipy.optimize.linear_sum_assignment``; falls back to a greedy
     matcher if SciPy is unavailable) to find the best one-to-one pairing.
  3. Reject any pairing whose IoU is below ``iou_threshold``.
  4. Matched tracks are updated with their new bounding box; unmatched
     tracks are aged (``time_since_update += 1``); unmatched detections
     spawn new tracks.
  5. Tracks that exceed ``max_age`` frames without a match are marked
     inactive and dropped from future matching.
  6. A track becomes "confirmed" once it has accumulated ``min_hits``
     matched detections, which suppresses one-frame false-positive tracks
     from ever being reported as gameplay events.

This tracker is intentionally simple and fully inspectable -- no learned
appearance model, no Kalman filter -- which keeps it fast, dependency-light,
and easy to reason about. It trades some robustness under heavy occlusion
for transparency and speed, which is documented in README.md. A stronger
tracker (e.g. ByteTrack) can be plugged in behind the same ``Tracker``
interface without touching the rest of the pipeline.
"""

from __future__ import annotations

import numpy as np

from ..detection.base import Detection
from ..utils.geometry import iou
from ..utils.logger import get_logger
from .base import Tracker
from .track import Track

logger = get_logger()

try:
    from scipy.optimize import linear_sum_assignment

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - exercised only without scipy installed
    _HAS_SCIPY = False


class IoUTracker(Tracker):
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.30,
        trail_length: int = 30,
    ) -> None:
        if max_age <= 0:
            raise ValueError("max_age must be positive.")
        if min_hits <= 0:
            raise ValueError("min_hits must be positive.")
        if not (0.0 <= iou_threshold <= 1.0):
            raise ValueError("iou_threshold must be within [0, 1].")

        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trail_length = trail_length

        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    def get_active_tracks(self) -> list[Track]:
        return [t for t in self._tracks.values() if t.active]

    def get_all_tracks(self) -> list[Track]:
        return list(self._tracks.values())

    def _build_cost_matrix(
        self, tracks: list[Track], detections: list[Detection]
    ) -> np.ndarray:
        cost = np.ones((len(tracks), len(detections)), dtype=np.float64)
        for i, track in enumerate(tracks):
            for j, det in enumerate(detections):
                if track.class_name != det.class_name:
                    continue
                score = iou(track.bounding_box, det.bounding_box)
                cost[i, j] = 1.0 - score
        return cost

    def _match(
        self, tracks: list[Track], detections: list[Detection]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Return (matched_pairs, unmatched_track_idx, unmatched_det_idx)."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        cost_matrix = self._build_cost_matrix(tracks, detections)

        if _HAS_SCIPY:
            row_idx, col_idx = linear_sum_assignment(cost_matrix)
            pairs = list(zip(row_idx.tolist(), col_idx.tolist()))
        else:
            pairs = _greedy_match(cost_matrix)

        matched: list[tuple[int, int]] = []
        matched_track_idx: set[int] = set()
        matched_det_idx: set[int] = set()

        for t_idx, d_idx in pairs:
            score = 1.0 - cost_matrix[t_idx, d_idx]
            if score >= self.iou_threshold:
                matched.append((t_idx, d_idx))
                matched_track_idx.add(t_idx)
                matched_det_idx.add(d_idx)

        unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_track_idx]
        unmatched_dets = [j for j in range(len(detections)) if j not in matched_det_idx]
        return matched, unmatched_tracks, unmatched_dets

    def update(self, detections: list[Detection], frame_id: int, timestamp: float) -> list[Track]:
        candidate_tracks = [t for t in self._tracks.values() if not t.is_stale(self.max_age)]

        matched, unmatched_track_idx, unmatched_det_idx = self._match(candidate_tracks, detections)

        for t_idx, d_idx in matched:
            track = candidate_tracks[t_idx]
            det = detections[d_idx]
            track.update(det.bounding_box, det.confidence, frame_id, timestamp)
            if not track.confirmed and track.hits >= self.min_hits:
                track.confirmed = True

        for t_idx in unmatched_track_idx:
            candidate_tracks[t_idx].mark_missed()

        for d_idx in unmatched_det_idx:
            det = detections[d_idx]
            new_track = Track(
                track_id=self._next_id,
                class_name=det.class_name,
                bounding_box=det.bounding_box,
                confidence=det.confidence,
                first_seen_frame=frame_id,
                first_seen_time=timestamp,
                trail_length=self.trail_length,
            )
            new_track.confirmed = self.min_hits <= 1
            self._tracks[self._next_id] = new_track
            self._next_id += 1

        # Age bookkeeping + retire stale tracks.
        for track in self._tracks.values():
            track.age = frame_id - track.first_seen_frame
            if track.is_stale(self.max_age):
                track.active = False

        return list(self._tracks.values())

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1


def _greedy_match(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Greedy fallback assignment used only if SciPy is unavailable."""
    pairs: list[tuple[int, int]] = []
    if cost_matrix.size == 0:
        return pairs
    flat_indices = np.argsort(cost_matrix, axis=None)
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    n_cols = cost_matrix.shape[1]
    for flat_idx in flat_indices:
        r, c = divmod(int(flat_idx), n_cols)
        if r in used_rows or c in used_cols:
            continue
        pairs.append((r, c))
        used_rows.add(r)
        used_cols.add(c)
    return pairs
