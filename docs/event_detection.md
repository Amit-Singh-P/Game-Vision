# Event Detection

## Core principle: events come from *transitions*, never single frames

`events/detector.py`'s `EventDetector.update()` compares the set of
confirmed, active tracks between the current call and the previous call,
and reacts only to changes in that set:

- A track becoming newly confirmed => a spawn-type event
  (`PLAYER_SPAWN`, `ENEMY_SPAWN`, `PROJECTILE_FIRED`, `POWERUP_APPEARED`).
- A previously-confirmed track disappearing => a
  disappearance-type event (`ENEMY_DESTROYED`, `ITEM_COLLECTED`,
  `POWERUP_COLLECTED`).

Because "confirmed" already requires `tracking.min_hits` consecutive
matched detections, and "disappeared" already requires
`tracking.max_age` consecutive *missed* detections (both enforced upstream
in `IoUTracker`), a single noisy frame can never fabricate a spawn or
destroy event -- the temporal confirmation is inherited directly from the
tracker's own hysteresis, not re-implemented ad hoc in the event layer.

## Other event types and their signals

| Event | Signal |
|---|---|
| `GAME_STARTED` | A confirmed `player` and a confirmed `enemy` are simultaneously present for the first time this session. |
| `GAME_OVER` | The player track has been absent for `game_state.player_missing_frames_for_game_over` consecutive frames after the game had started. |
| `PLAYER_HIT` | A confirmed `player` track's bounding box overlaps (IoU > 0) a confirmed `enemy`/`projectile` track's bounding box, debounced with a cooldown window (`hit_cooldown_frames`, default 15 frames) per (threat, player) pair so a sustained overlap doesn't fire dozens of duplicate events. |
| `OBJECT_ENTERED_REGION` / `OBJECT_EXITED_REGION` | A track's center crosses a configured polygon boundary (`utils.geometry.point_in_polygon`), from outside to inside or vice versa. |

## Every event's shape

```json
{
    "event_type": "ENEMY_DESTROYED",
    "timestamp": 12.45,
    "frame_id": 374,
    "related_track_ids": [4],
    "confidence": 0.9,
    "metadata": {"class_name": "enemy", "last_position": [512.0, 288.0]}
}
```

## Documented heuristics, not claims of game understanding

`ITEM_COLLECTED` / `POWERUP_COLLECTED` are inferred purely from an
item/powerup track disappearing -- GameVision cannot distinguish "the
player picked this up" from "this object left the frame" or "the detector
lost track of it" without additional game-specific signal (e.g. a
proximity check to the player, or a score-HUD reading). This is a
deliberate simplification, documented here rather than silently assumed to
be perfectly accurate. The `metadata.last_position` field is included
specifically so a downstream consumer can apply their own
proximity-to-player heuristic if higher precision is required.

Similarly, `PLAYER_HIT` is inferred from bounding-box overlap, not from a
health/damage HUD reading (GameVision has no HUD-parsing component) -- it
is a reasonable proxy, not a guarantee that the game logic actually
registered damage.
