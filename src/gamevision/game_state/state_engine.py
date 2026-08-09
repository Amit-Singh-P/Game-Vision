"""Deterministic, heuristic game-state inference.

GameVision does not "understand" arbitrary games. For the bundled demo
configuration, state is inferred from simple, observable, and honestly
documented visual signals:

  - PLAYING: a confirmed player track and at least one other confirmed
    gameplay object (enemy/item/projectile/powerup) are present.
  - GAME_OVER: the player has been absent for
    ``player_missing_frames_for_game_over`` consecutive frames after the
    game had started.
  - PAUSED: no tracked objects have moved meaningfully for
    ``static_scene_frames_for_pause`` consecutive frames, despite objects
    still being present (approximates a frozen/paused screen).
  - MENU: no gameplay-class objects are present at all and the game has
    not yet started.
  - UNKNOWN: insufficient signal to decide.

Every transition requires ``state_confirmation_frames`` consecutive frames
of supporting evidence before it is applied, which prevents single-frame
detector noise from flipping the reported state.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..tracking.track import Track

_MOTION_EPSILON_PX_PER_SEC = 4.0


class GameState(str, Enum):
    MENU = "MENU"
    PLAYING = "PLAYING"
    PAUSED = "PAUSED"
    GAME_OVER = "GAME_OVER"
    UNKNOWN = "UNKNOWN"


@dataclass
class GameStateResult:
    state: GameState
    frame_id: int
    timestamp: float
    confidence: float
    changed: bool


class GameStateEngine:
    def __init__(
        self,
        player_missing_frames_for_game_over: int = 60,
        static_scene_frames_for_pause: int = 45,
        state_confirmation_frames: int = 5,
    ) -> None:
        self.player_missing_frames_for_game_over = player_missing_frames_for_game_over
        self.static_scene_frames_for_pause = static_scene_frames_for_pause
        self.state_confirmation_frames = state_confirmation_frames

        self.current_state = GameState.UNKNOWN
        self._pending_state: GameState | None = None
        self._pending_streak = 0

        self._player_missing_streak = 0
        self._static_scene_streak = 0
        self._game_started = False

    def _candidate_state(self, tracks: list[Track]) -> GameState:
        confirmed = [t for t in tracks if t.confirmed and t.active]
        has_player = any(t.class_name == "player" for t in confirmed)
        has_other_gameplay_object = any(t.class_name != "player" for t in confirmed)

        if has_player:
            self._player_missing_streak = 0
        else:
            self._player_missing_streak += 1

        if not confirmed:
            all_static = False
        else:
            all_static = all(t.speed < _MOTION_EPSILON_PX_PER_SEC for t in confirmed)

        if all_static and confirmed:
            self._static_scene_streak += 1
        else:
            self._static_scene_streak = 0

        if has_player and has_other_gameplay_object:
            self._game_started = True

        if (
            self._game_started
            and self._player_missing_streak >= self.player_missing_frames_for_game_over
        ):
            return GameState.GAME_OVER

        if not confirmed and not self._game_started:
            return GameState.MENU

        if self._game_started and self._static_scene_streak >= self.static_scene_frames_for_pause:
            return GameState.PAUSED

        if has_player and has_other_gameplay_object:
            return GameState.PLAYING

        if not confirmed:
            return GameState.UNKNOWN

        return self.current_state if self.current_state != GameState.UNKNOWN else GameState.UNKNOWN

    def update(self, tracks: list[Track], frame_id: int, timestamp: float) -> GameStateResult:
        candidate = self._candidate_state(tracks)
        changed = False

        if candidate == self.current_state:
            self._pending_state = None
            self._pending_streak = 0
        else:
            if candidate == self._pending_state:
                self._pending_streak += 1
            else:
                self._pending_state = candidate
                self._pending_streak = 1

            if self._pending_streak >= self.state_confirmation_frames:
                self.current_state = candidate
                self._pending_state = None
                self._pending_streak = 0
                changed = True

        confidence = 1.0
        if self._pending_state is not None:
            confidence = min(1.0, self._pending_streak / self.state_confirmation_frames)

        return GameStateResult(
            state=self.current_state,
            frame_id=frame_id,
            timestamp=timestamp,
            confidence=round(confidence, 3),
            changed=changed,
        )
