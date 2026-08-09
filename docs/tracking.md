# Tracking

## Algorithm: IoU-based assignment (`tracking/iou_tracker.py`)

Per frame:

1. Build a cost matrix (`1 - IoU`) between every active/recently-lost track
   and every current-frame detection, restricted to same-class pairs
   (a `player` detection can never match an `enemy` track).
2. Solve the assignment problem with `scipy.optimize.linear_sum_assignment`
   (the Hungarian algorithm), which finds the globally optimal one-to-one
   pairing rather than a first-match-wins greedy pairing. If SciPy isn't
   installed, a greedy fallback (`_greedy_match`) is used instead, sorting
   all candidate pairs by cost and assigning greedily.
3. Reject any pairing whose IoU is below `tracking.iou_threshold`
   (default 0.30) -- a low-IoU "match" is worse than no match.
4. Matched tracks call `Track.update(...)`, which folds the new bounding
   box into position/velocity/acceleration history (see below).
5. Unmatched tracks are aged via `time_since_update += 1`.
6. Unmatched detections spawn new `Track`s with a fresh, monotonically
   increasing `track_id`.
7. Tracks with `time_since_update > tracking.max_age` (default 30 frames)
   are marked `active = False` and stop participating in future matching.

## Track confirmation

A track only becomes `confirmed = True` once it has accumulated
`tracking.min_hits` (default 3) matched detections. This single mechanism
is what prevents a single spurious detection from:

- Being drawn on the HUD (`overlay.draw_tracks` skips unconfirmed tracks
  by default).
- Firing a spawn event (`events/detector.py` only reacts to *newly
  confirmed* tracks).

## Motion smoothing (`tracking/track.py`)

Raw frame-to-frame center displacement is noisy (detector jitter, bounding
box size fluctuation). `Track.update()` applies exponential smoothing
(`_VELOCITY_SMOOTHING_ALPHA = 0.5`) to the instantaneous velocity estimate:

```
smoothed_v = alpha * instant_v + (1 - alpha) * previous_smoothed_v
```

Acceleration is derived from the change in smoothed speed between
consecutive updates, once at least two history points exist.

## Why IoU tracking, not DeepSORT/ByteTrack, by default

IoU-only tracking has no learned appearance model and no motion prediction
(no Kalman filter) -- it is intentionally the simplest tracker that could
plausibly work. This trades robustness under heavy occlusion or fast,
erratic motion for:

- **Zero extra dependencies or trained re-identification weights.**
- **Full transparency** -- every match/mismatch decision is explainable
  from a single IoU number, which made the tracker easy to unit-test
  exhaustively (`tests/test_tracking.py`).
- **Speed** -- no appearance embedding extraction per detection.

The `Tracker` abstract base class (`tracking/base.py`) means a stronger
tracker can be added later (e.g. a ByteTrack adapter via the optional
`supervision` dependency) without touching any other pipeline stage.

## Known limitation

Under heavy occlusion (two same-class objects overlapping, then
separating), a pure-IoU tracker can swap identities, since it has no
appearance cues to disambiguate. This is a known, documented trade-off, not
an oversight.
