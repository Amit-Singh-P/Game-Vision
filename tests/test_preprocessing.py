import numpy as np

from gamevision.pipeline.preprocessing import apply_hud_mask
from gamevision.utils.config import HudMaskRegion


def test_apply_hud_mask_blanks_configured_region():
    frame = np.full((100, 200, 3), 255, dtype=np.uint8)  # all-white frame
    region = HudMaskRegion(name="minimap", box=(0.0, 0.0, 0.2, 0.3))  # top-left corner
    masked = apply_hud_mask(frame, [region])

    # Masked corner should be black.
    assert masked[0:30, 0:40].max() == 0
    # Untouched area should remain white.
    assert masked[50:60, 100:150].min() == 255


def test_apply_hud_mask_does_not_mutate_original_frame():
    frame = np.full((50, 50, 3), 200, dtype=np.uint8)
    region = HudMaskRegion(name="corner", box=(0.0, 0.0, 0.5, 0.5))
    apply_hud_mask(frame, [region])
    assert frame.min() == 200  # original untouched


def test_apply_hud_mask_no_regions_returns_same_frame():
    frame = np.full((50, 50, 3), 123, dtype=np.uint8)
    result = apply_hud_mask(frame, [])
    assert result is frame


def test_apply_hud_mask_multiple_regions():
    frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    regions = [
        HudMaskRegion(name="top", box=(0.0, 0.0, 1.0, 0.1)),
        HudMaskRegion(name="bottom", box=(0.0, 0.9, 1.0, 1.0)),
    ]
    masked = apply_hud_mask(frame, regions)
    assert masked[0:10, :].max() == 0
    assert masked[90:100, :].max() == 0
    assert masked[50:60, 50:60].min() == 255
