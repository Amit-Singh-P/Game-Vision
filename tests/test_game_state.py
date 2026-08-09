from gamevision.game_state.state_engine import GameState, GameStateEngine
from gamevision.tracking.track import Track


def _track(track_id, class_name, box, confirmed=True, active=True, speed=0.0):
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


def test_menu_state_when_no_objects_and_not_started():
    engine = GameStateEngine(state_confirmation_frames=1)
    result = engine.update([], frame_id=0, timestamp=0.0)
    assert result.state == GameState.MENU


def test_playing_state_requires_player_and_other_object():
    engine = GameStateEngine(state_confirmation_frames=1)
    player = _track(1, "player", (0, 0, 10, 10))
    enemy = _track(2, "enemy", (50, 50, 60, 60))
    result = engine.update([player, enemy], frame_id=0, timestamp=0.0)
    assert result.state == GameState.PLAYING


def test_state_requires_confirmation_frames_before_switching():
    engine = GameStateEngine(state_confirmation_frames=3)
    player = _track(1, "player", (0, 0, 10, 10))
    enemy = _track(2, "enemy", (50, 50, 60, 60))

    r0 = engine.update([player, enemy], frame_id=0, timestamp=0.0)
    assert r0.state == GameState.UNKNOWN  # not yet confirmed
    r1 = engine.update([player, enemy], frame_id=1, timestamp=1 / 30.0)
    assert r1.state == GameState.UNKNOWN
    r2 = engine.update([player, enemy], frame_id=2, timestamp=2 / 30.0)
    assert r2.state == GameState.PLAYING
    assert r2.changed is True


def test_game_over_transition_after_player_missing():
    engine = GameStateEngine(
        player_missing_frames_for_game_over=3,
        state_confirmation_frames=1,
    )
    player = _track(1, "player", (0, 0, 10, 10))
    enemy = _track(2, "enemy", (50, 50, 60, 60))

    engine.update([player, enemy], frame_id=0, timestamp=0.0)

    last_result = None
    for frame_id in range(1, 5):
        last_result = engine.update([enemy], frame_id=frame_id, timestamp=frame_id / 30.0)

    assert last_result.state == GameState.GAME_OVER


def test_paused_state_when_scene_is_static():
    engine = GameStateEngine(
        static_scene_frames_for_pause=2,
        state_confirmation_frames=1,
    )
    player = _track(1, "player", (0, 0, 10, 10), speed=0.0)
    enemy = _track(2, "enemy", (50, 50, 60, 60), speed=0.0)

    engine.update([player, enemy], frame_id=0, timestamp=0.0)  # becomes PLAYING
    engine.update([player, enemy], frame_id=1, timestamp=1 / 30.0)  # static streak 1
    result = engine.update([player, enemy], frame_id=2, timestamp=2 / 30.0)  # static streak 2 -> PAUSED

    assert result.state == GameState.PAUSED
