"""Per-object track state: identity, motion history, and smoothed kinematics."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from ..utils.geometry import BBox, bbox_center

# Exponential moving-average smoothing factor for velocity estimates.
# Lower = smoother/more lag, higher = more responsive/noisier.
_VELOCITY_SMOOTHING_ALPHA = 0.5


@dataclass
class TrackHistoryPoint:
    frame_id: int
    timestamp: float
    x: float
    y: float
    width: float
    height: float
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    speed: float = 0.0


@dataclass
class Track:
    """A persistent tracked gameplay object.

    A Track is created the first time a detection cannot be matched to an
    existing track, and is retired (marked inactive) once it has gone
    ``max_age`` frames without a matching detection.
    """

    track_id: int
    class_name: str
    bounding_box: BBox
    confidence: float
    first_seen_frame: int
    first_seen_time: float
    trail_length: int = 30

    last_seen_frame: int = field(init=False)
    last_seen_time: float = field(init=False)
    age: int = field(default=0)
    hits: int = field(default=1)
    time_since_update: int = field(default=0)
    active: bool = field(default=True)
    confirmed: bool = field(default=False)

    velocity_x: float = field(default=0.0)
    velocity_y: float = field(default=0.0)
    speed: float = field(default=0.0)
    acceleration: float = field(default=0.0)

    history: deque[TrackHistoryPoint] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.last_seen_frame = self.first_seen_frame
        self.last_seen_time = self.first_seen_time
        self.history = deque(maxlen=self.trail_length)
        cx, cy = bbox_center(self.bounding_box)
        w = self.bounding_box[2] - self.bounding_box[0]
        h = self.bounding_box[3] - self.bounding_box[1]
        self.history.append(
            TrackHistoryPoint(
                frame_id=self.first_seen_frame,
                timestamp=self.first_seen_time,
                x=cx,
                y=cy,
                width=w,
                height=h,
            )
        )

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bounding_box)

    @property
    def direction_degrees(self) -> float | None:
        """Movement heading in degrees (0 = +x axis, CCW), or None if stationary."""
        if self.speed <= 1e-6:
            return None
        return math.degrees(math.atan2(self.velocity_y, self.velocity_x))

    def update(self, bounding_box: BBox, confidence: float, frame_id: int, timestamp: float) -> None:
        """Fold a new matched detection into this track's state."""
        prev_speed = self.speed
        prev_point = self.history[-1] if self.history else None

        self.bounding_box = bounding_box
        self.confidence = confidence
        self.last_seen_frame = frame_id
        self.last_seen_time = timestamp
        self.time_since_update = 0
        self.hits += 1
        self.active = True

        cx, cy = bbox_center(bounding_box)
        w = bounding_box[2] - bounding_box[0]
        h = bounding_box[3] - bounding_box[1]

        instant_vx, instant_vy = 0.0, 0.0
        if prev_point is not None:
            dt = max(timestamp - prev_point.timestamp, 1e-6)
            instant_vx = (cx - prev_point.x) / dt
            instant_vy = (cy - prev_point.y) / dt

        # Exponential smoothing to reduce per-frame detector jitter.
        self.velocity_x = (
            _VELOCITY_SMOOTHING_ALPHA * instant_vx
            + (1 - _VELOCITY_SMOOTHING_ALPHA) * self.velocity_x
        )
        self.velocity_y = (
            _VELOCITY_SMOOTHING_ALPHA * instant_vy
            + (1 - _VELOCITY_SMOOTHING_ALPHA) * self.velocity_y
        )
        new_speed = math.hypot(self.velocity_x, self.velocity_y)

        # Acceleration only becomes meaningful once we have some history.
        if len(self.history) >= 2:
            dt = max(timestamp - prev_point.timestamp, 1e-6) if prev_point else 1e-6
            self.acceleration = (new_speed - prev_speed) / dt
        self.speed = new_speed

        self.history.append(
            TrackHistoryPoint(
                frame_id=frame_id,
                timestamp=timestamp,
                x=cx,
                y=cy,
                width=w,
                height=h,
                velocity_x=self.velocity_x,
                velocity_y=self.velocity_y,
                speed=self.speed,
            )
        )

    def mark_missed(self) -> None:
        self.time_since_update += 1

    def is_stale(self, max_age: int) -> bool:
        return self.time_since_update > max_age

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "bounding_box": [round(v, 2) for v in self.bounding_box],
            "center": [round(v, 2) for v in self.center],
            "confidence": round(self.confidence, 4),
            "velocity_x": round(self.velocity_x, 3),
            "velocity_y": round(self.velocity_y, 3),
            "speed": round(self.speed, 3),
            "acceleration": round(self.acceleration, 3),
            "direction_degrees": (
                round(self.direction_degrees, 1) if self.direction_degrees is not None else None
            ),
            "age": self.age,
            "hits": self.hits,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "active": self.active,
            "confirmed": self.confirmed,
        }
