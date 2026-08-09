import numpy as np
import pytest

from gamevision.detection.base import Detection
from gamevision.detection.mock_detector import MockDetector


def test_detection_derives_center_and_area():
    det = Detection(
        class_id=0,
        class_name="player",
        confidence=0.9,
        bounding_box=(10.0, 20.0, 30.0, 60.0),
        frame_id=0,
        timestamp=0.0,
    )
    assert det.center == (20.0, 40.0)
    assert det.area == pytest.approx(20.0 * 40.0)


def test_detection_to_dict_rounds_values():
    det = Detection(
        class_id=1,
        class_name="enemy",
        confidence=0.87654,
        bounding_box=(0.0, 0.0, 10.0, 10.0),
        frame_id=5,
        timestamp=1.23456,
    )
    d = det.to_dict()
    assert d["confidence"] == 0.8765
    assert d["frame_id"] == 5


def test_mock_detector_replays_script():
    script = {
        0: [("player", 0.95, (0, 0, 10, 10))],
        1: [("player", 0.94, (2, 0, 12, 10)), ("enemy", 0.80, (50, 50, 70, 70))],
    }
    detector = MockDetector(script=script, class_names=["player", "enemy"])
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    dets_frame0 = detector.detect(frame, frame_id=0, timestamp=0.0)
    assert len(dets_frame0) == 1
    assert dets_frame0[0].class_name == "player"

    dets_frame1 = detector.detect(frame, frame_id=1, timestamp=1 / 30)
    assert len(dets_frame1) == 2

    dets_frame2 = detector.detect(frame, frame_id=2, timestamp=2 / 30)
    assert dets_frame2 == []


def test_mock_detector_applies_confidence_threshold():
    script = {0: [("enemy", 0.20, (0, 0, 10, 10)), ("enemy", 0.90, (20, 20, 30, 30))]}
    detector = MockDetector(script=script, class_names=["enemy"], confidence_threshold=0.5)
    frame = np.zeros((50, 50, 3), dtype=np.uint8)

    dets = detector.detect(frame, frame_id=0, timestamp=0.0)
    assert len(dets) == 1
    assert dets[0].confidence == 0.90


def test_mock_detector_unknown_class_gets_id_minus_one():
    script = {0: [("mystery_object", 0.99, (0, 0, 5, 5))]}
    detector = MockDetector(script=script, class_names=["player"])
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    dets = detector.detect(frame, frame_id=0, timestamp=0.0)
    assert dets[0].class_id == -1
