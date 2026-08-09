"""Temporal, transition-based gameplay event detection.

Events are never derived from a single frame. Instead, this module compares
the *set of confirmed, active tracks* between consecutive frames and reacts
to transitions:

  - A track becoming "confirmed" (i.e. it survived ``min_hits`` consecutive
    matched detections in the tracker) => a *_SPAWN / *_APPEARED / *_FIRED
    event. This reuses the tracker's own temporal-confirmation logic, so a
    single spurious detection can never fabricate a spawn event.

  - A previously-confirmed track disappearing (i.e. the tracker aged it out
    after ``max_age`` consecutive missed frames) => a *_DESTROYED /
    *_COLLECTED event. Because the tracker only drops a track after
    ``max_age`` missed frames, a single dropped detection cannot fabricate
    a disappearance event either.

  - PLAYER_HIT is inferred from bounding-box overlap between the player and
    an enemy/projectile track, debounced with a cooldown window so a single
    sustained overlap does not fire dozens of duplicate events.

  - GAME_STARTED / GAME_OVER are derived from sustained presence/absence of
    the player track, confirmed over a configurable number of frames.

  - OBJECT_ENTERED_REGION / OBJECT_EXITED_REGION are derived from a track's
    center crossing a configured polygon boundary (see utils.geometry).
"""

from __future__ import annotations

from ..tracking.track import Track
from ..utils.config import RegionConfig
from ..utils.geometry import iou, point_in_polygon
from .event import EventType, GameEvent

_SPAWN_EVENT_BY_CLASS: dict[str, EventType] = {
    "player": EventType.PLAYER_SPAWN,
    "enemy": EventType.ENEMY_SPAWN,
    "projectile": EventType.PROJECTILE_FIRED,
    "powerup": EventType.POWERUP_APPEARED,
}

_DISAPPEARANCE_EVENT_BY_CLASS: dict[str, EventType] = {
    "enemy": EventType.ENEMY_DESTROYED,
    "item": EventType.ITEM_COLLECTED,
    "powerup": EventType.POWERUP_COLLECTED,
}


class EventDetector:
    def __init__(
        self,
        player_missing_frames_for_game_over: int = 60,
        state_confirmation_frames: int = 5,
        hit_cooldown_frames: int = 15,
        regions: list[RegionConfig] | None = None,
    ) -> None:
        self.player_missing_frames_for_game_over = player_missing_frames_for_game_over
        self.state_confirmation_frames = state_confirmation_frames
        self.hit_cooldown_frames = hit_cooldown_frames
        self.regions = regions or []

        self._previous_confirmed_ids: set[int] = set()
        self._known_track_ref: dict[int, Track] = {}
        self._game_started = False
        self._player_missing_streak = 0
        self._game_over_emitted = False
        self._last_hit_frame: dict[tuple[int, int], int] = {}
        self._region_membership: dict[tuple[int, str], bool] = {}

    def update(self, tracks: list[Track], frame_id: int, timestamp: float) -> list[GameEvent]:
        events: list[GameEvent] = []

        confirmed_active = {t.track_id: t for t in tracks if t.confirmed and t.active}
        for tid, t in confirmed_active.items():
            self._known_track_ref[tid] = t

        events.extend(self._detect_spawns(confirmed_active, frame_id, timestamp))
        events.extend(self._detect_disappearances(confirmed_active, frame_id, timestamp))
        events.extend(self._detect_game_state_transitions(confirmed_active, frame_id, timestamp))
        events.extend(self._detect_player_hits(confirmed_active, frame_id, timestamp))
        events.extend(self._detect_region_transitions(confirmed_active, frame_id, timestamp))

        self._previous_confirmed_ids = set(confirmed_active.keys())
        return events

    def _detect_spawns(self, confirmed_active: dict[int, Track], frame_id: int, timestamp: float) -> list[GameEvent]:
        events: list[GameEvent] = []
        newly_confirmed = set(confirmed_active) - self._previous_confirmed_ids
        for tid in newly_confirmed:
            track = confirmed_active[tid]
            event_type = _SPAWN_EVENT_BY_CLASS.get(track.class_name)
            if event_type is None:
                continue
            events.append(
                GameEvent(
                    event_type=event_type,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    related_track_ids=[tid],
                    confidence=min(1.0, track.hits / max(track.hits, 1)),
                    metadata={"class_name": track.class_name},
                )
            )
        return events

    def _detect_disappearances(self, confirmed_active: dict[int, Track], frame_id: int, timestamp: float) -> list[GameEvent]:
        events: list[GameEvent] = []
        lost_ids = self._previous_confirmed_ids - set(confirmed_active)
        for tid in lost_ids:
            track = self._known_track_ref.get(tid)
            if track is None:
                continue
            event_type = _DISAPPEARANCE_EVENT_BY_CLASS.get(track.class_name)
            if event_type is None:
                continue
            events.append(
                GameEvent(
                    event_type=event_type,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    related_track_ids=[tid],
                    confidence=0.9,
                    metadata={
                        "class_name": track.class_name,
                        "last_position": [round(v, 2) for v in track.center],
                    },
                )
            )
        return events

    def _detect_game_state_transitions(
        self, confirmed_active: dict[int, Track], frame_id: int, timestamp: float
    ) -> list[GameEvent]:
        events: list[GameEvent] = []
        has_player = any(t.class_name == "player" for t in confirmed_active.values())
        has_enemy = any(t.class_name == "enemy" for t in confirmed_active.values())

        if not self._game_started and has_player and has_enemy:
            self._game_started = True
            events.append(
                GameEvent(
                    event_type=EventType.GAME_STARTED,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    confidence=1.0,
                )
            )

        if has_player:
            self._player_missing_streak = 0
            self._game_over_emitted = False
        elif self._game_started:
            self._player_missing_streak += 1
            if (
                self._player_missing_streak >= self.player_missing_frames_for_game_over
                and not self._game_over_emitted
            ):
                self._game_over_emitted = True
                events.append(
                    GameEvent(
                        event_type=EventType.GAME_OVER,
                        frame_id=frame_id,
                        timestamp=timestamp,
                        confidence=0.85,
                        metadata={"player_missing_frames": self._player_missing_streak},
                    )
                )
        return events

    def _detect_player_hits(
        self, confirmed_active: dict[int, Track], frame_id: int, timestamp: float
    ) -> list[GameEvent]:
        events: list[GameEvent] = []
        players = [t for t in confirmed_active.values() if t.class_name == "player"]
        threats = [t for t in confirmed_active.values() if t.class_name in ("enemy", "projectile")]

        for player in players:
            for threat in threats:
                overlap = iou(player.bounding_box, threat.bounding_box)
                if overlap <= 0.0:
                    continue
                key = (threat.track_id, player.track_id)
                last_frame = self._last_hit_frame.get(key, -10_000)
                if frame_id - last_frame < self.hit_cooldown_frames:
                    continue
                self._last_hit_frame[key] = frame_id
                events.append(
                    GameEvent(
                        event_type=EventType.PLAYER_HIT,
                        frame_id=frame_id,
                        timestamp=timestamp,
                        related_track_ids=[player.track_id, threat.track_id],
                        confidence=round(min(1.0, 0.5 + overlap), 3),
                        metadata={"overlap_iou": round(overlap, 3), "source_class": threat.class_name},
                    )
                )
        return events

    def _detect_region_transitions(
        self, confirmed_active: dict[int, Track], frame_id: int, timestamp: float
    ) -> list[GameEvent]:
        events: list[GameEvent] = []
        if not self.regions:
            return events

        for track in confirmed_active.values():
            for region in self.regions:
                key = (track.track_id, region.name)
                inside = point_in_polygon(track.center, region.points)
                was_inside = self._region_membership.get(key, False)

                if inside and not was_inside:
                    events.append(
                        GameEvent(
                            event_type=EventType.OBJECT_ENTERED_REGION,
                            frame_id=frame_id,
                            timestamp=timestamp,
                            related_track_ids=[track.track_id],
                            confidence=1.0,
                            metadata={"region": region.name, "class_name": track.class_name},
                        )
                    )
                elif was_inside and not inside:
                    events.append(
                        GameEvent(
                            event_type=EventType.OBJECT_EXITED_REGION,
                            frame_id=frame_id,
                            timestamp=timestamp,
                            related_track_ids=[track.track_id],
                            confidence=1.0,
                            metadata={"region": region.name, "class_name": track.class_name},
                        )
                    )
                self._region_membership[key] = inside
        return events
