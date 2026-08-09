"""Region-of-interest helpers used by visualization and event detection."""

from __future__ import annotations

from ..utils.config import RegionConfig


def region_centroid(region: RegionConfig) -> tuple[float, float]:
    xs = [p[0] for p in region.points]
    ys = [p[1] for p in region.points]
    return sum(xs) / len(xs), sum(ys) / len(ys)
