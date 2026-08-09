"""Typed configuration loading for GameVision's game_config.yaml files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """Raised when a configuration file is missing, malformed, or invalid."""


@dataclass
class ClassConfig:
    name: str
    enabled: bool = True
    color_bgr: tuple[int, int, int] | None = None


@dataclass
class DetectionConfig:
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.40
    iou_threshold: float = 0.50
    input_resolution: int = 640
    device: str = "auto"


@dataclass
class TrackingConfig:
    algorithm: str = "iou"
    max_age: int = 30
    min_hits: int = 3
    iou_threshold: float = 0.30
    trail_length: int = 30


@dataclass
class GameStateConfig:
    player_missing_frames_for_game_over: int = 60
    static_scene_frames_for_pause: int = 45
    state_confirmation_frames: int = 5


@dataclass
class RegionConfig:
    name: str
    points: list[tuple[float, float]]


@dataclass
class HudMaskRegion:
    """A rectangular screen area to blank out before detection.

    ``box`` is ``(x1, y1, x2, y2)`` as fractions of frame width/height
    (0.0-1.0), so the same config works regardless of the video's actual
    resolution. Typical use: minimaps, kill feeds, ability/ammo bars, or
    any other fixed HUD element that could otherwise trigger false-positive
    detections or simply waste detector capacity on non-gameplay pixels.
    """

    name: str
    box: tuple[float, float, float, float]


@dataclass
class PreprocessingConfig:
    hud_mask_enabled: bool = False
    hud_mask_regions: list[HudMaskRegion] = field(default_factory=list)


@dataclass
class GameVisionConfig:
    game_name: str
    classes: dict[str, ClassConfig]
    detection: DetectionConfig
    tracking: TrackingConfig
    game_state: GameStateConfig
    regions: list[RegionConfig] = field(default_factory=list)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    def enabled_class_names(self) -> list[str]:
        return [c.name for c in self.classes.values() if c.enabled]


_DEFAULT_PALETTE = [
    (66, 135, 245),   # blue
    (66, 245, 135),   # green
    (245, 66, 66),    # red
    (245, 200, 66),   # amber
    (200, 66, 245),   # purple
    (66, 245, 230),   # cyan
    (245, 66, 173),   # pink
    (150, 150, 150),  # gray
]


def _require(d: dict, key: str, ctx: str) -> Any:
    if key not in d:
        raise ConfigError(f"Missing required key '{key}' in '{ctx}' section.")
    return d[key]


def load_config(path: str | Path) -> GameVisionConfig:
    """Load and validate a game_config.yaml file into a ``GameVisionConfig``."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level config in '{path}' must be a mapping.")

    game_section = raw.get("game", {}) or {}
    game_name = game_section.get("name", "unknown_game")

    classes_section = raw.get("classes", {}) or {}
    if not classes_section:
        raise ConfigError("Config must define at least one entry under 'classes'.")

    classes: dict[str, ClassConfig] = {}
    for idx, (class_key, class_val) in enumerate(classes_section.items()):
        class_val = class_val or {}
        color = class_val.get("color_bgr")
        color_tuple = tuple(color) if color else _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)]
        classes[class_key] = ClassConfig(
            name=class_key,
            enabled=bool(class_val.get("enabled", True)),
            color_bgr=color_tuple,  # type: ignore[arg-type]
        )

    det_section = raw.get("detection", {}) or {}
    detection = DetectionConfig(
        model_path=det_section.get("model_path", "yolov8n.pt"),
        confidence_threshold=float(det_section.get("confidence_threshold", 0.40)),
        iou_threshold=float(det_section.get("iou_threshold", 0.50)),
        input_resolution=int(det_section.get("input_resolution", 640)),
        device=det_section.get("device", "auto"),
    )
    if not (0.0 <= detection.confidence_threshold <= 1.0):
        raise ConfigError("detection.confidence_threshold must be within [0, 1].")
    if not (0.0 <= detection.iou_threshold <= 1.0):
        raise ConfigError("detection.iou_threshold must be within [0, 1].")

    track_section = raw.get("tracking", {}) or {}
    tracking = TrackingConfig(
        algorithm=track_section.get("algorithm", "iou"),
        max_age=int(track_section.get("max_age", 30)),
        min_hits=int(track_section.get("min_hits", 3)),
        iou_threshold=float(track_section.get("iou_threshold", 0.30)),
        trail_length=int(track_section.get("trail_length", 30)),
    )
    if tracking.max_age <= 0:
        raise ConfigError("tracking.max_age must be a positive integer.")
    if tracking.min_hits <= 0:
        raise ConfigError("tracking.min_hits must be a positive integer.")

    gs_section = raw.get("game_state", {}) or {}
    game_state = GameStateConfig(
        player_missing_frames_for_game_over=int(
            gs_section.get("player_missing_frames_for_game_over", 60)
        ),
        static_scene_frames_for_pause=int(
            gs_section.get("static_scene_frames_for_pause", 45)
        ),
        state_confirmation_frames=int(gs_section.get("state_confirmation_frames", 5)),
    )

    regions_section = raw.get("regions", []) or []
    regions: list[RegionConfig] = []
    for r in regions_section:
        name = _require(r, "name", "regions")
        points_raw = _require(r, "points", "regions")
        points = [tuple(p) for p in points_raw]
        if len(points) < 3:
            raise ConfigError(f"Region '{name}' must define at least 3 points.")
        regions.append(RegionConfig(name=name, points=points))  # type: ignore[arg-type]

    preprocess_section = raw.get("preprocessing", {}) or {}
    hud_mask_section = preprocess_section.get("hud_mask", {}) or {}
    hud_mask_enabled = bool(hud_mask_section.get("enabled", False))
    hud_mask_regions: list[HudMaskRegion] = []
    for r in hud_mask_section.get("regions", []) or []:
        name = _require(r, "name", "preprocessing.hud_mask.regions")
        box_raw = _require(r, "box", "preprocessing.hud_mask.regions")
        if len(box_raw) != 4:
            raise ConfigError(f"HUD mask region '{name}' box must have exactly 4 values [x1, y1, x2, y2].")
        x1, y1, x2, y2 = (float(v) for v in box_raw)
        for v, label in ((x1, "x1"), (y1, "y1"), (x2, "x2"), (y2, "y2")):
            if not (0.0 <= v <= 1.0):
                raise ConfigError(
                    f"HUD mask region '{name}' {label}={v} must be within [0, 1] "
                    "(fractions of frame width/height, not pixels)."
                )
        if x1 >= x2 or y1 >= y2:
            raise ConfigError(f"HUD mask region '{name}' must have x1 < x2 and y1 < y2.")
        hud_mask_regions.append(HudMaskRegion(name=name, box=(x1, y1, x2, y2)))

    preprocessing = PreprocessingConfig(
        hud_mask_enabled=hud_mask_enabled,
        hud_mask_regions=hud_mask_regions,
    )

    return GameVisionConfig(
        game_name=game_name,
        classes=classes,
        detection=detection,
        tracking=tracking,
        game_state=game_state,
        regions=regions,
        preprocessing=preprocessing,
        raw=raw,
    )
