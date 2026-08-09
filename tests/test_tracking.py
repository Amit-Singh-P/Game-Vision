import pytest

from gamevision.detection.base import Detection
from gamevision.tracking.iou_tracker import IoUTracker
from gamevision.utils.geometry import iou


def _det(class_name, box, frame_id, timestamp, confidence=0.9):
    return Detection(
        class_id=0,
        class_name=class_name,
        confidence=confidence,
        bounding_box=box,
        frame_id=frame_id,
        timestamp=timestamp,
    )


def test_iou_identical_boxes_is_one():
    box = (0.0, 0.0, 10.0, 10.0)
    assert iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (100.0, 100.0, 110.0, 110.0)
    assert iou(a, b) == 0.0


def test_iou_matching_partial_overlap():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 0.0, 15.0, 10.0)
    # intersection: 5x10=50, union: 100+100-50=150
    assert iou(a, b) == pytest.approx(50.0 / 150.0)


def test_track_creation_on_first_detection():
    tracker = IoUTracker(max_age=5, min_hits=1, iou_threshold=0.3)
    dets = [_det("player", (0, 0, 20, 20), 0, 0.0)]
    tracks = tracker.update(dets, frame_id=0, timestamp=0.0)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].hits == 1


def test_track_persistence_across_frames_same_id():
    tracker = IoUTracker(max_age=5, min_hits=1, iou_threshold=0.3)
    ids_seen = []
    box = (0.0, 0.0, 20.0, 20.0)
    for frame_id in range(5):
        # small consistent motion, should stay matched to the same track
        moved_box = (box[0] + frame_id, box[1], box[2] + frame_id, box[3])
        dets = [_det("enemy", moved_box, frame_id, frame_id / 30.0)]
        tracks = tracker.update(dets, frame_id=frame_id, timestamp=frame_id / 30.0)
        active = [t for t in tracks if t.active]
        assert len(active) == 1
        ids_seen.append(active[0].track_id)
    assert len(set(ids_seen)) == 1, "Track ID should remain stable across frames"


def test_track_confirmed_after_min_hits():
    tracker = IoUTracker(max_age=5, min_hits=3, iou_threshold=0.3)
    box = (0.0, 0.0, 20.0, 20.0)
    for frame_id in range(3):
        dets = [_det("player", box, frame_id, frame_id / 30.0)]
        tracks = tracker.update(dets, frame_id=frame_id, timestamp=frame_id / 30.0)
    assert tracks[0].confirmed is True
    assert tracks[0].hits == 3


def test_track_not_confirmed_before_min_hits():
    tracker = IoUTracker(max_age=5, min_hits=3, iou_threshold=0.3)
    dets = [_det("player", (0, 0, 20, 20), 0, 0.0)]
    tracks = tracker.update(dets, frame_id=0, timestamp=0.0)
    assert tracks[0].confirmed is False


def test_track_deletion_after_max_age():
    tracker = IoUTracker(max_age=2, min_hits=1, iou_threshold=0.3)
    dets = [_det("enemy", (0, 0, 20, 20), 0, 0.0)]
    tracker.update(dets, frame_id=0, timestamp=0.0)

    # Feed empty detections for more frames than max_age.
    tracker.update([], frame_id=1, timestamp=1 / 30.0)
    tracker.update([], frame_id=2, timestamp=2 / 30.0)
    tracks = tracker.update([], frame_id=3, timestamp=3 / 30.0)

    assert all(not t.active for t in tracks)


def test_different_classes_never_match():
    tracker = IoUTracker(max_age=5, min_hits=1, iou_threshold=0.1)
    box = (0.0, 0.0, 20.0, 20.0)
    tracker.update([_det("player", box, 0, 0.0)], frame_id=0, timestamp=0.0)
    tracks = tracker.update([_det("enemy", box, 1, 1 / 30.0)], frame_id=1, timestamp=1 / 30.0)
    # Same box, different class -> must NOT merge into a single track.
    active_ids = {t.track_id for t in tracks if t.active}
    assert len(active_ids) == 2


def test_velocity_estimation_moving_right():
    tracker = IoUTracker(max_age=5, min_hits=1, iou_threshold=0.1)
    for frame_id in range(3):
        x = frame_id * 10.0
        box = (x, 0.0, x + 20.0, 20.0)
        tracks = tracker.update([_det("projectile", box, frame_id, frame_id / 30.0)], frame_id=frame_id, timestamp=frame_id / 30.0)
    track = [t for t in tracks if t.active][0]
    assert track.velocity_x > 0
    assert track.speed > 0
