"""Reusable geometry utilities for pose, tracking and behavior analysis.

All functions are pure NumPy: no OpenCV, no ML frameworks, fully
deterministic and unit-testable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
Point = tuple[float, float]


# --------------------------------------------------------------------------- #
# Angles
# --------------------------------------------------------------------------- #
def angle_at_point(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Angle ABC (degrees) at vertex ``b`` formed by segments BA and BC.

    Returns 180 when the points are collinear through b, 0 when a and c
    coincide with b. Robust to zero-length segments.
    """
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    v1 = np.array([ax - bx, ay - by])
    v2 = np.array([cx - bx, cy - by])
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cosine = float(np.dot(v1, v2) / (n1 * n2))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def torso_angle_from_vertical(shoulder_center: Sequence[float], hip_center: Sequence[float]) -> float:
    """Angle (degrees) between the torso axis and the vertical axis.

    0 degrees = perfectly upright; 90 = horizontal (lying).
    """
    axis = np.array(
        [hip_center[0] - shoulder_center[0], hip_center[1] - shoulder_center[1]],
        dtype=float,
    )
    norm = float(np.linalg.norm(axis))
    if norm < 1e-6:
        return 0.0
    vertical = np.array([0.0, 1.0])  # image y grows downward
    cosine = abs(float(np.dot(axis, vertical)) / norm)
    cosine = float(np.clip(cosine, 0.0, 1.0))
    return math.degrees(math.acos(cosine))


def direction_angle(v1: Sequence[float], v2: Sequence[float]) -> float:
    """Angle (degrees) between two 2D vectors."""
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cosine = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


# --------------------------------------------------------------------------- #
# Distances and centers
# --------------------------------------------------------------------------- #
def euclidean_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Euclidean distance between two points (2D or 3D)."""
    a = np.asarray(p1, dtype=float)
    b = np.asarray(p2, dtype=float)
    return float(np.linalg.norm(a - b))


def midpoint(p1: Sequence[float], p2: Sequence[float]) -> Point:
    return (float(p1[0] + p2[0]) / 2.0, float(p1[1] + p2[1]) / 2.0)


def bbox_center(bbox: BBox) -> Point:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_aspect_ratio(bbox: BBox) -> float:
    """width / height of a bbox (>= 1.0 means wider than tall)."""
    height = max(bbox[3] - bbox[1], 1e-6)
    return (bbox[2] - bbox[0]) / height


def bbox_area(bbox: BBox) -> float:
    return max(bbox[2] - bbox[0], 0.0) * max(bbox[3] - bbox[1], 0.0)


def bbox_intersection(bbox_a: BBox, bbox_b: BBox) -> float:
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])
    return max(x2 - x1, 0.0) * max(y2 - y1, 0.0)


def bbox_iou(bbox_a: BBox, bbox_b: BBox) -> float:
    """Intersection-over-union between two xyxy boxes."""
    union = bbox_area(bbox_a) + bbox_area(bbox_b) - bbox_intersection(bbox_a, bbox_b)
    if union <= 0:
        return 0.0
    return bbox_intersection(bbox_a, bbox_b) / union


def normalize_bbox(bbox: BBox, frame_width: int, frame_height: int) -> BBox:
    """Clip a bbox to frame bounds."""
    x1 = float(np.clip(bbox[0], 0, frame_width))
    y1 = float(np.clip(bbox[1], 0, frame_height))
    x2 = float(np.clip(bbox[2], 0, frame_width))
    y2 = float(np.clip(bbox[3], 0, frame_height))
    return (x1, y1, x2, y2)


# --------------------------------------------------------------------------- #
# Orientation and posture
# --------------------------------------------------------------------------- #
def body_orientation(
    bbox: BBox,
    torso_angle: float | None = None,
    aspect_threshold: float = 1.05,
    angle_threshold: float = 45.0,
) -> str:
    """Classify coarse body orientation: 'vertical' | 'horizontal' | 'uncertain'.

    Uses the torso angle when available, otherwise the bbox aspect ratio.
    """
    if torso_angle is not None:
        if torso_angle >= angle_threshold:
            return "horizontal"
        if torso_angle <= angle_threshold * 0.6:
            return "vertical"
        return "uncertain"
    ratio = bbox_aspect_ratio(bbox)
    if ratio >= aspect_threshold:
        return "horizontal"
    if ratio <= aspect_threshold * 0.6:
        return "vertical"
    return "uncertain"


# --------------------------------------------------------------------------- #
# Polygon zones
# --------------------------------------------------------------------------- #
def point_in_polygon(point: Sequence[float], polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon test (border-inclusive via eps)."""
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = float(polygon[i][0]), float(polygon[i][1])
        x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        if (y1 > y) != (y2 > y):
            x_intersect = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < x_intersect:
                inside = not inside
    return inside


# --------------------------------------------------------------------------- #
# Signal smoothing
# --------------------------------------------------------------------------- #
def moving_average(values: Sequence[float], window: int) -> float:
    """Mean of the last ``window`` values (all values if fewer)."""
    if not values:
        return 0.0
    window = max(1, int(window))
    recent = values[-window:]
    return float(np.mean(recent))


def exponential_moving_average(prev: float, value: float, alpha: float = 0.2) -> float:
    """Next EMA value given previous EMA, new sample and smoothing factor."""
    if prev == 0.0:
        return value
    return alpha * value + (1.0 - alpha) * prev


def clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))
