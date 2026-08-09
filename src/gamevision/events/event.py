"""GameEvent data model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EventType(str, Enum):
    PLAYER_SPAWN = "PLAYER_SPAWN"
    ENEMY_SPAWN = "ENEMY_SPAWN"
    ENEMY_DESTROYED = "ENEMY_DESTROYED"
    PLAYER_HIT = "PLAYER_HIT"
    PROJECTILE_FIRED = "PROJECTILE_FIRED"
    ITEM_COLLECTED = "ITEM_COLLECTED"
    POWERUP_APPEARED = "POWERUP_APPEARED"
    POWERUP_COLLECTED = "POWERUP_COLLECTED"
    GAME_STARTED = "GAME_STARTED"
    GAME_OVER = "GAME_OVER"
    OBJECT_ENTERED_REGION = "OBJECT_ENTERED_REGION"
    OBJECT_EXITED_REGION = "OBJECT_EXITED_REGION"


@dataclass
class GameEvent:
    event_type: EventType
    frame_id: int
    timestamp: float
    related_track_ids: list[int] = field(default_factory=list)
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_type": self.event_type.value,
            "timestamp": round(self.timestamp, 3),
            "frame_id": self.frame_id,
            "related_track_ids": self.related_track_ids,
            "confidence": round(self.confidence, 3),
            "metadata": self.metadata,
        }
