"""Trajectory trail rendering: fading motion trails per tracked object."""

from __future__ import annotations

import cv2
import numpy as np

from ..tracking.track import Track
from ..utils.config import GameVisionConfig
from .overlay import _class_color


def draw_trajectories(
    frame: np.ndarray,
    tracks: list[Track],
    config: GameVisionConfig,
    max_points: int | None = None,
) -> np.ndarray:
    """Draw a fading polyline trail through each active track's recent history."""
    for track in tracks:
        if not track.active or len(track.history) < 2:
            continue

        color = _class_color(config, track.class_name)
        points = list(track.history)
        if max_points is not None:
            points = points[-max_points:]

        n = len(points)
        for i in range(1, n):
            p1 = (int(points[i - 1].x), int(points[i - 1].y))
            p2 = (int(points[i].x), int(points[i].y))
            alpha = i / n  # older segments fade out
            faded_color = tuple(int(c * (0.25 + 0.75 * alpha)) for c in color)
            thickness = 1 if alpha < 0.6 else 2
            cv2.line(frame, p1, p2, faded_color, thickness, cv2.LINE_AA)

        last = points[-1]
        cv2.circle(frame, (int(last.x), int(last.y)), 3, color, -1, cv2.LINE_AA)
    return frame
