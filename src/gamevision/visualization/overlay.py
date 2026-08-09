"""OpenCV-based HUD rendering: bounding boxes, track labels, and stats panel."""

from __future__ import annotations

import cv2
import numpy as np

from ..detection.base import Detection
from ..game_state.state_engine import GameState
from ..tracking.track import Track
from ..utils.config import GameVisionConfig

_DEFAULT_COLOR = (200, 200, 200)
_HUD_BG = (20, 20, 20)
_HUD_TEXT = (240, 240, 240)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _class_color(config: GameVisionConfig, class_name: str) -> tuple[int, int, int]:
    class_cfg = config.classes.get(class_name)
    if class_cfg and class_cfg.color_bgr:
        return tuple(int(c) for c in class_cfg.color_bgr)  # type: ignore[return-value]
    return _DEFAULT_COLOR


def draw_tracks(
    frame: np.ndarray,
    tracks: list[Track],
    config: GameVisionConfig,
    show_only_confirmed: bool = True,
) -> np.ndarray:
    """Draw bounding boxes and 'ClassName #id  conf%' labels for active tracks."""
    for track in tracks:
        if not track.active:
            continue
        if show_only_confirmed and not track.confirmed:
            continue

        color = _class_color(config, track.class_name)
        x1, y1, x2, y2 = (int(v) for v in track.bounding_box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{track.class_name.upper()} #{track.track_id}"
        conf_label = f"{track.confidence * 100:.0f}%"

        (text_w, text_h), _ = cv2.getTextSize(label, _FONT, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), _FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, conf_label, (x1 + 3, y2 + 15), _FONT, 0.45, color, 1, cv2.LINE_AA)
    return frame


def draw_raw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Debug-mode helper: draw raw (pre-tracking) detections as thin dashed-style boxes."""
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bounding_box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(
            frame,
            f"{det.class_name} {det.confidence:.2f}",
            (x1, max(0, y1 - 18)),
            _FONT,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


def draw_velocity_vectors(frame: np.ndarray, tracks: list[Track], scale: float = 0.3) -> np.ndarray:
    for track in tracks:
        if not track.active or track.speed < 1.0:
            continue
        cx, cy = track.center
        end = (int(cx + track.velocity_x * scale), int(cy + track.velocity_y * scale))
        cv2.arrowedLine(frame, (int(cx), int(cy)), end, (0, 255, 255), 2, tipLength=0.3)
    return frame


def draw_hud(
    frame: np.ndarray,
    fps: float,
    inference_ms: float,
    track_count: int,
    detection_count: int,
    state: GameState,
    event_count: int,
    title: str = "GAMEVISION",
) -> np.ndarray:
    """Draw the top title bar and bottom stats panel described in the README."""
    height, width = frame.shape[:2]

    # Top bar
    cv2.rectangle(frame, (0, 0), (width, 34), _HUD_BG, -1)
    cv2.putText(frame, title, (10, 23), _FONT, 0.7, _HUD_TEXT, 2, cv2.LINE_AA)
    fps_text = f"FPS: {fps:.1f}"
    (fps_w, _), _ = cv2.getTextSize(fps_text, _FONT, 0.6, 2)
    cv2.putText(frame, fps_text, (width - fps_w - 10, 23), _FONT, 0.6, (120, 255, 120), 2, cv2.LINE_AA)

    # Bottom panel
    panel_h = 92
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - panel_h), (width, height), _HUD_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    state_color = {
        GameState.PLAYING: (120, 255, 120),
        GameState.PAUSED: (60, 200, 255),
        GameState.GAME_OVER: (80, 80, 255),
        GameState.MENU: (200, 200, 200),
        GameState.UNKNOWN: (150, 150, 150),
    }.get(state, _HUD_TEXT)

    y0 = height - panel_h + 22
    cv2.putText(frame, f"STATE: {state.value}", (10, y0), _FONT, 0.55, state_color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"TRACKS: {track_count}     DETECTIONS: {detection_count}",
        (10, y0 + 26),
        _FONT,
        0.5,
        _HUD_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"INFERENCE: {inference_ms:.1f}ms",
        (10, y0 + 50),
        _FONT,
        0.5,
        _HUD_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"EVENTS: {event_count}",
        (250, y0 + 50),
        _FONT,
        0.5,
        _HUD_TEXT,
        1,
        cv2.LINE_AA,
    )
    return frame


def draw_event_marker(frame: np.ndarray, text: str) -> np.ndarray:
    """Flash a short-lived text banner near the top when a notable event fires."""
    height, width = frame.shape[:2]
    (text_w, text_h), _ = cv2.getTextSize(text, _FONT, 0.6, 2)
    x = (width - text_w) // 2
    cv2.rectangle(frame, (x - 8, 40), (x + text_w + 8, 40 + text_h + 14), (0, 140, 255), -1)
    cv2.putText(frame, text, (x, 40 + text_h + 4), _FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def draw_hud_mask_regions(frame: np.ndarray, regions, color: tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
    """Debug-mode helper: outline configured HUD mask regions so they can be visually tuned."""
    height, width = frame.shape[:2]
    for region in regions:
        x1f, y1f, x2f, y2f = region.box
        x1, y1, x2, y2 = int(x1f * width), int(y1f * height), int(x2f * width), int(y2f * height)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"mask:{region.name}", (x1 + 3, y1 + 14), _FONT, 0.4, color, 1, cv2.LINE_AA)
    return frame


def draw_regions(frame: np.ndarray, regions, color: tuple[int, int, int] = (255, 180, 0)) -> np.ndarray:
    for region in regions:
        pts = np.array([[int(x), int(y)] for x, y in region.points], dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
        cv2.putText(frame, region.name, tuple(pts[0]), _FONT, 0.45, color, 1, cv2.LINE_AA)
    return frame
