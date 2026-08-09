import textwrap

import pytest

from gamevision.analytics.metrics import AnalyticsEngine, evaluate_against_ground_truth
from gamevision.detection.base import Detection
from gamevision.tracking.track import Track
from gamevision.utils.config import ConfigError, load_config


def _det(class_name, confidence, box, frame_id=0):
    return Detection(
        class_id=0,
        class_name=class_name,
        confidence=confidence,
        bounding_box=box,
        frame_id=frame_id,
        timestamp=frame_id / 30.0,
    )


def _track(track_id, class_name, box, confirmed=True, active=True, speed=1.0):
    t = Track(
        track_id=track_id,
        class_name=class_name,
        bounding_box=box,
        confidence=0.9,
        first_seen_frame=0,
        first_seen_time=0.0,
    )
    t.confirmed = confirmed
    t.active = active
    t.speed = speed
    return t


def test_analytics_records_detections_and_confidence_stats():
    engine = AnalyticsEngine()
    dets = [_det("player", 0.9, (0, 0, 10, 10)), _det("enemy", 0.7, (20, 20, 30, 30))]
    engine.record_frame(frame_id=0, detections=dets, tracks=[])
    stats = engine.confidence_stats()
    assert stats.count == 2
    assert stats.mean == pytest.approx(0.8)


def test_analytics_player_visibility_percentage():
    engine = AnalyticsEngine()
    player = _track(1, "player", (0, 0, 10, 10))
    engine.record_frame(frame_id=0, detections=[], tracks=[player])
    engine.record_frame(frame_id=1, detections=[], tracks=[])  # no player visible
    assert engine.player_visibility_percentage() == 50.0


def test_analytics_unique_tracked_objects_and_speed():
    engine = AnalyticsEngine()
    t1 = _track(1, "enemy", (0, 0, 10, 10), speed=5.0)
    t2 = _track(2, "enemy", (50, 50, 60, 60), speed=15.0)
    engine.record_frame(frame_id=0, detections=[], tracks=[t1, t2])
    assert engine.average_object_speed() == pytest.approx(10.0)
    summary = engine.summary(video_fps=30.0, processing_fps=25.0, avg_inference_ms=12.0)
    assert summary["unique_tracked_objects"] == 2


def test_evaluate_against_ground_truth_perfect_match():
    predicted = {0: [("player", (0, 0, 10, 10))]}
    ground_truth = {0: [("player", (0, 0, 10, 10))]}
    result = evaluate_against_ground_truth(predicted, ground_truth, iou_threshold=0.5)
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1_score == 1.0


def test_evaluate_against_ground_truth_with_false_positive_and_negative():
    predicted = {
        0: [
            ("player", (0, 0, 10, 10)),      # true positive
            ("enemy", (200, 200, 210, 210)),  # false positive (no matching GT)
        ]
    }
    ground_truth = {
        0: [
            ("player", (0, 0, 10, 10)),
            ("item", (300, 300, 310, 310)),   # missed -> false negative
        ]
    }
    result = evaluate_against_ground_truth(predicted, ground_truth, iou_threshold=0.5)
    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)


def test_evaluate_never_fabricates_metrics_when_no_overlap():
    predicted = {0: [("enemy", (0, 0, 10, 10))]}
    ground_truth = {0: [("enemy", (500, 500, 510, 510))]}
    result = evaluate_against_ground_truth(predicted, ground_truth, iou_threshold=0.5)
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1_score == 0.0


def test_config_loading_valid_yaml(tmp_path):
    config_text = textwrap.dedent(
        """
        game:
          name: test_game
        classes:
          player:
            enabled: true
          enemy:
            enabled: false
        detection:
          confidence_threshold: 0.5
          iou_threshold: 0.4
        tracking:
          max_age: 10
          min_hits: 2
        """
    )
    config_path = tmp_path / "game_config.yaml"
    config_path.write_text(config_text)

    config = load_config(config_path)
    assert config.game_name == "test_game"
    assert config.enabled_class_names() == ["player"]
    assert config.detection.confidence_threshold == 0.5
    assert config.tracking.max_age == 10


def test_config_loading_missing_file_raises():
    with pytest.raises(ConfigError):
        load_config("/nonexistent/path/game_config.yaml")


def test_config_loading_missing_classes_raises(tmp_path):
    config_path = tmp_path / "bad_config.yaml"
    config_path.write_text("game:\n  name: test\n")
    with pytest.raises(ConfigError):
        load_config(config_path)


def test_config_loading_hud_mask_region(tmp_path):
    config_text = textwrap.dedent(
        """
        game:
          name: test_game
        classes:
          player:
            enabled: true
        preprocessing:
          hud_mask:
            enabled: true
            regions:
              - name: minimap
                box: [0.0, 0.0, 0.2, 0.2]
        """
    )
    config_path = tmp_path / "game_config.yaml"
    config_path.write_text(config_text)

    config = load_config(config_path)
    assert config.preprocessing.hud_mask_enabled is True
    assert len(config.preprocessing.hud_mask_regions) == 1
    assert config.preprocessing.hud_mask_regions[0].name == "minimap"
    assert config.preprocessing.hud_mask_regions[0].box == (0.0, 0.0, 0.2, 0.2)


def test_config_loading_hud_mask_region_out_of_range_raises(tmp_path):
    config_text = textwrap.dedent(
        """
        game:
          name: test_game
        classes:
          player:
            enabled: true
        preprocessing:
          hud_mask:
            enabled: true
            regions:
              - name: bad_region
                box: [0.0, 0.0, 1.5, 0.2]
        """
    )
    config_path = tmp_path / "bad_config.yaml"
    config_path.write_text(config_text)
    with pytest.raises(ConfigError):
        load_config(config_path)


def test_config_loading_invalid_confidence_threshold_raises(tmp_path):
    config_text = textwrap.dedent(
        """
        game:
          name: test_game
        classes:
          player:
            enabled: true
        detection:
          confidence_threshold: 1.5
        """
    )
    config_path = tmp_path / "bad_config.yaml"
    config_path.write_text(config_text)
    with pytest.raises(ConfigError):
        load_config(config_path)
