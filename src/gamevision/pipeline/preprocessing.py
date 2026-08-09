"""Pre-detection frame preprocessing: HUD masking.

Fixed screen overlays (minimaps, kill feeds, ability/ammo bars, streamer
webcam overlays, ...) are common in gameplay footage and can either waste
detector capacity or trigger false-positive detections on UI elements that
are not gameplay objects at all. ``apply_hud_mask`` blanks out configured
rectangular regions *before* the frame reaches the detector, using
normalized (0.0-1.0) coordinates so the same config works across any
recording resolution.

This only affects the copy of the frame handed to the detector -- the
original frame (and therefore the output video) is left untouched, so
masking never affects what the user sees, only what the model sees.
"""

from __future__ import annotations

import numpy as np

from ..utils.config import HudMaskRegion


def apply_hud_mask(
    frame: np.ndarray,
    regions: list[HudMaskRegion],
    fill_value: int = 0,
) -> np.ndarray:
    """Return a copy of ``frame`` with each configured region blacked out.

    Args:
        frame: BGR frame, shape (H, W, 3).
        regions: HUD regions to mask, in normalized fractional coordinates.
        fill_value: Pixel value (0-255) to fill masked regions with.
            Defaults to solid black.
    """
    if not regions:
        return frame

    height, width = frame.shape[:2]
    masked = frame.copy()

    for region in regions:
        x1_frac, y1_frac, x2_frac, y2_frac = region.box
        x1 = max(0, min(width, int(round(x1_frac * width))))
        y1 = max(0, min(height, int(round(y1_frac * height))))
        x2 = max(0, min(width, int(round(x2_frac * width))))
        y2 = max(0, min(height, int(round(y2_frac * height))))
        if x2 <= x1 or y2 <= y1:
            continue
        masked[y1:y2, x1:x2] = fill_value

    return masked
