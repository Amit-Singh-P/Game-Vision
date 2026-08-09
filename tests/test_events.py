from gamevision.events.detector import EventDetector
from gamevision.events.event import EventType
from gamevision.tracking.track import Track
from gamevision.utils.config import RegionConfig


def _track(track_id, class_name, box, confirmed=True, active=True):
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
    return t


def test_enemy_spawn_event_fires_once_on_confirmation():
    detector = EventDetector()
    enemy = _track(1, "enemy", (0, 0, 10, 10))

    events_frame0 = detector.update([enemy], frame_id=0, timestamp=0.0)
    assert any(e.event_type == EventType.ENEMY_SPAWN for e in events_frame0)

    events_frame1 = detector.update([enemy], frame_id=1, timestamp=1 / 30.0)
    assert not any(e.event_type == EventType.ENEMY_SPAWN for e in events_frame1)


def test_enemy_destroyed_event_on_disappearance():
    detector = EventDetector()
    enemy = _track(4, "enemy", (0, 0, 10, 10))

    detector.update([enemy], frame_id=0, timestamp=0.0)
    detector.update([enemy], frame_id=1, timestamp=1 / 30.0)

    # Enemy #4 disappears (tracker aged it out -> no longer active/confirmed).
    events = detector.update([], frame_id=2, timestamp=2 / 30.0)

    destroyed = [e for e in events if e.event_type == EventType.ENEMY_DESTROYED]
    assert len(destroyed) == 1
    assert destroyed[0].related_track_ids == [4]


def test_item_collected_on_disappearance():
    detector = EventDetector()
    item = _track(7, "item", (0, 0, 10, 10))
    detector.update([item], frame_id=0, timestamp=0.0)
    events = detector.update([], frame_id=1, timestamp=1 / 30.0)
    assert any(e.event_type == EventType.ITEM_COLLECTED for e in events)


def test_game_started_requires_player_and_enemy():
    detector = EventDetector()
    player = _track(1, "player", (0, 0, 10, 10))

    events = detector.update([player], frame_id=0, timestamp=0.0)
    assert not any(e.event_type == EventType.GAME_STARTED for e in events)

    enemy = _track(2, "enemy", (50, 50, 60, 60))
    events = detector.update([player, enemy], frame_id=1, timestamp=1 / 30.0)
    assert any(e.event_type == EventType.GAME_STARTED for e in events)


def test_game_over_after_sustained_player_absence():
    detector = EventDetector(player_missing_frames_for_game_over=3)
    player = _track(1, "player", (0, 0, 10, 10))
    enemy = _track(2, "enemy", (50, 50, 60, 60))

    detector.update([player, enemy], frame_id=0, timestamp=0.0)  # GAME_STARTED here

    all_events = []
    for frame_id in range(1, 5):
        all_events.extend(detector.update([enemy], frame_id=frame_id, timestamp=frame_id / 30.0))

    assert any(e.event_type == EventType.GAME_OVER for e in all_events)


def test_player_hit_detected_on_overlap_and_debounced():
    detector = EventDetector(hit_cooldown_frames=5)
    player = _track(1, "player", (0, 0, 20, 20))
    enemy = _track(2, "enemy", (10, 10, 30, 30))  # overlaps player

    events_f0 = detector.update([player, enemy], frame_id=0, timestamp=0.0)
    hits_f0 = [e for e in events_f0 if e.event_type == EventType.PLAYER_HIT]
    assert len(hits_f0) == 1

    # Same overlap next frame should be suppressed by the cooldown window.
    events_f1 = detector.update([player, enemy], frame_id=1, timestamp=1 / 30.0)
    hits_f1 = [e for e in events_f1 if e.event_type == EventType.PLAYER_HIT]
    assert len(hits_f1) == 0


def test_region_enter_and_exit_events():
    region = RegionConfig(name="zone", points=[(0, 0), (100, 0), (100, 100), (0, 100)])
    detector = EventDetector(regions=[region])

    outside = _track(1, "enemy", (200, 200, 210, 210))
    events = detector.update([outside], frame_id=0, timestamp=0.0)
    assert not any(e.event_type == EventType.OBJECT_ENTERED_REGION for e in events)

    inside = _track(1, "enemy", (10, 10, 20, 20))
    events = detector.update([inside], frame_id=1, timestamp=1 / 30.0)
    assert any(e.event_type == EventType.OBJECT_ENTERED_REGION for e in events)

    outside_again = _track(1, "enemy", (300, 300, 310, 310))
    events = detector.update([outside_again], frame_id=2, timestamp=2 / 30.0)
    assert any(e.event_type == EventType.OBJECT_EXITED_REGION for e in events)
