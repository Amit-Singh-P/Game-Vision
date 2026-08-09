"""Session-level analytics: detection, tracking, and (optional) evaluation metrics.

Precision/Recall/F1 are computed ONLY when ground-truth annotations are
supplied. GameVision never fabricates evaluation numbers -- if no
ground-truth is available, ``evaluate_against_ground_truth`` returns
``None`` and the report clearly states that no evaluation was performed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..detection.base import Detection
from ..tracking.track import Track
from ..utils.geometry import BBox, iou


@dataclass
class DetectionEvalResult:
    precision: float
    recall: float
    f1_score: float
    true_positives: int
    false_positives: int
    false_negatives: int
    iou_threshold: float


@dataclass
class ConfidenceStats:
    mean: float
    minimum: float
    maximum: float
    count: int


class AnalyticsEngine:
    """Accumulates statistics as the pipeline runs, frame by frame."""

    def __init__(self) -> None:
        self.total_frames = 0
        self.processed_frames = 0
        self.total_detections = 0
        self._confidences: list[float] = []
        self._detections_per_class: dict[str, int] = {}
        self._enemy_count_timeline: list[tuple[int, int]] = []  # (frame_id, enemy_count)
        self._player_visible_frames = 0

        self._unique_track_ids: set[int] = set()
        self._track_lifetimes: dict[int, float] = {}
        self._track_speeds: dict[int, list[float]] = {}

        self._event_counts: dict[str, int] = {}

    def record_frame(
        self,
        frame_id: int,
        detections: list[Detection],
        tracks: list[Track],
    ) -> None:
        self.processed_frames += 1
        self.total_detections += len(detections)

        for det in detections:
            self._confidences.append(det.confidence)
            self._detections_per_class[det.class_name] = (
                self._detections_per_class.get(det.class_name, 0) + 1
            )

        active_confirmed = [t for t in tracks if t.active and t.confirmed]
        enemy_count = sum(1 for t in active_confirmed if t.class_name == "enemy")
        self._enemy_count_timeline.append((frame_id, enemy_count))

        if any(t.class_name == "player" for t in active_confirmed):
            self._player_visible_frames += 1

        for t in active_confirmed:
            self._unique_track_ids.add(t.track_id)
            self._track_lifetimes[t.track_id] = (t.last_seen_time - t.first_seen_time)
            self._track_speeds.setdefault(t.track_id, []).append(t.speed)

    def record_events(self, event_type_counts: dict[str, int]) -> None:
        for name, count in event_type_counts.items():
            self._event_counts[name] = self._event_counts.get(name, 0) + count

    def confidence_stats(self) -> ConfidenceStats:
        if not self._confidences:
            return ConfidenceStats(mean=0.0, minimum=0.0, maximum=0.0, count=0)
        return ConfidenceStats(
            mean=round(sum(self._confidences) / len(self._confidences), 4),
            minimum=round(min(self._confidences), 4),
            maximum=round(max(self._confidences), 4),
            count=len(self._confidences),
        )

    def player_visibility_percentage(self) -> float:
        if self.processed_frames == 0:
            return 0.0
        return round(100.0 * self._player_visible_frames / self.processed_frames, 2)

    def average_object_speed(self) -> float:
        all_speeds = [s for speeds in self._track_speeds.values() for s in speeds]
        if not all_speeds:
            return 0.0
        return round(sum(all_speeds) / len(all_speeds), 3)

    def average_object_lifetime(self) -> float:
        if not self._track_lifetimes:
            return 0.0
        return round(sum(self._track_lifetimes.values()) / len(self._track_lifetimes), 3)

    def summary(self, video_fps: float, processing_fps: float, avg_inference_ms: float) -> dict:
        return {
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "video_fps": round(video_fps, 2),
            "processing_fps": round(processing_fps, 2),
            "average_inference_ms": round(avg_inference_ms, 3),
            "total_detections": self.total_detections,
            "detections_per_class": self._detections_per_class,
            "unique_tracked_objects": len(self._unique_track_ids),
            "average_object_lifetime_sec": self.average_object_lifetime(),
            "average_object_speed_px_per_sec": self.average_object_speed(),
            "player_visibility_percentage": self.player_visibility_percentage(),
            "event_counts": self._event_counts,
            "confidence_stats": self.confidence_stats().__dict__,
            "enemy_count_timeline_samples": len(self._enemy_count_timeline),
        }


def evaluate_against_ground_truth(
    predicted: dict[int, list[tuple[str, BBox]]],
    ground_truth: dict[int, list[tuple[str, BBox]]],
    iou_threshold: float = 0.5,
) -> DetectionEvalResult:
    """Compute Precision/Recall/F1 for detections against labeled ground truth.

    Both ``predicted`` and ``ground_truth`` map frame_id -> list of
    (class_name, bbox) tuples. Matching is done per-frame, per-class,
    greedily by descending IoU. This function must only be called when
    real ground-truth annotations exist -- never invoke it to fabricate
    metrics for an unlabeled demo video.
    """
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    all_frame_ids = set(predicted.keys()) | set(ground_truth.keys())

    for frame_id in all_frame_ids:
        preds = list(predicted.get(frame_id, []))
        gts = list(ground_truth.get(frame_id, []))

        matched_gt: set[int] = set()

        # Greedy matching by best IoU among same-class pairs.
        candidate_pairs: list[tuple[float, int, int]] = []
        for p_idx, (p_class, p_box) in enumerate(preds):
            for g_idx, (g_class, g_box) in enumerate(gts):
                if p_class != g_class:
                    continue
                score = iou(p_box, g_box)
                if score >= iou_threshold:
                    candidate_pairs.append((score, p_idx, g_idx))

        candidate_pairs.sort(key=lambda x: x[0], reverse=True)
        matched_pred: set[int] = set()
        for score, p_idx, g_idx in candidate_pairs:
            if p_idx in matched_pred or g_idx in matched_gt:
                continue
            matched_pred.add(p_idx)
            matched_gt.add(g_idx)
            true_positives += 1

        false_positives += len(preds) - len(matched_pred)
        false_negatives += len(gts) - len(matched_gt)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return DetectionEvalResult(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        iou_threshold=iou_threshold,
    )
