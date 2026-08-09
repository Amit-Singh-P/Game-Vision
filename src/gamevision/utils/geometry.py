"""Pure-function geometry helpers shared across detection/tracking modules.

Bounding boxes are represented as ``(x1, y1, x2, y2)`` tuples in pixel
coordinates, with ``x1 < x2`` and ``y1 < y2``.
"""

from __future__ import annotations

import math
from typing import Tuple

BBox = Tuple[float, float, float, float]


def bbox_area(box: BBox) -> float:
    x1, y1, x2, y2 = box
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return width * height


def bbox_center(box: BBox) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection-over-Union of two axis-aligned boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area <= 0.0:
        return 0.0

    area_a = bbox_area(box_a)
    area_b = bbox_area(box_b)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def point_in_polygon(point: Tuple[float, float], polygon: list[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test. ``polygon`` is a list of (x, y) vertices."""
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside
