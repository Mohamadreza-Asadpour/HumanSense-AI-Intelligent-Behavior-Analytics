"""Unit tests: geometry utilities and pose landmarks."""

from __future__ import annotations

import math

import numpy as np
import pytest
from app.pose.geometry import (
    angle_at_point,
    bbox_aspect_ratio,
    bbox_center,
    bbox_iou,
    body_orientation,
    clamp,
    direction_angle,
    euclidean_distance,
    exponential_moving_average,
    midpoint,
    moving_average,
    normalize_bbox,
    point_in_polygon,
    torso_angle_from_vertical,
)
from app.pose.landmarks import (
    KEYPOINT_NAMES,
    KP,
    NUM_KEYPOINTS,
    PersonPose,
    keypoints_from_coco_array,
    normalize_keypoints_to_bbox,
    visible_keypoint_count,
)


class TestAngles:
    def test_collinear_points_give_180(self) -> None:
        assert angle_at_point((0, 1), (0, 0), (0, -1)) == pytest.approx(180.0)

    def test_perpendicular_points_give_90(self) -> None:
        assert angle_at_point((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)

    def test_degenerate_segments_give_zero(self) -> None:
        assert angle_at_point((1, 1), (1, 1), (2, 2)) == 0.0

    def test_torso_upright_is_zero_degrees(self) -> None:
        assert torso_angle_from_vertical((5, 2), (5, 4)) == pytest.approx(0.0)

    def test_torso_horizontal_is_90_degrees(self) -> None:
        assert torso_angle_from_vertical((0, 5), (5, 5)) == pytest.approx(90.0)

    def test_direction_angle(self) -> None:
        assert direction_angle((1, 0), (0, 1)) == pytest.approx(90.0)
        assert direction_angle((1, 0), (1, 0)) == pytest.approx(0.0)
        assert direction_angle((0, 0), (1, 0)) == 0.0  # zero vector


class TestBBoxes:
    def test_center_and_aspect(self) -> None:
        assert bbox_center((0, 0, 10, 20)) == (5.0, 10.0)
        assert bbox_aspect_ratio((0, 0, 30, 10)) == pytest.approx(3.0)
        assert bbox_aspect_ratio((0, 0, 10, 10)) == pytest.approx(1.0)

    def test_iou_identical_and_disjoint(self) -> None:
        assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
        assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    def test_iou_half_overlap(self) -> None:
        value = bbox_iou((0, 0, 10, 10), (0, 0, 10, 5))
        assert value == pytest.approx(0.5)

    def test_normalize_bbox_clips(self) -> None:
        assert normalize_bbox((-5, -5, 50, 200), 100, 100) == (0.0, 0.0, 50.0, 100.0)


class TestPointsAndPolygons:
    def test_euclidean_distance_2d_3d(self) -> None:
        assert euclidean_distance((0, 0), (3, 4)) == pytest.approx(5.0)
        assert euclidean_distance((0, 0, 0), (1, 1, 1)) == pytest.approx(math.sqrt(3))

    def test_midpoint(self) -> None:
        assert midpoint((0, 0), (10, 20)) == (5.0, 10.0)

    def test_point_in_polygon_inside_outside_border(self) -> None:
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert point_in_polygon((5, 5), square)
        assert not point_in_polygon((15, 5), square)

    def test_polygon_needs_three_points(self) -> None:
        assert not point_in_polygon((5, 5), [(0, 0), (10, 10)])


class TestOrientationAndSignals:
    def test_body_orientation_from_bbox(self) -> None:
        assert body_orientation((0, 0, 100, 30)) == "horizontal"
        assert body_orientation((0, 0, 30, 100)) == "vertical"

    def test_body_orientation_from_torso_angle(self) -> None:
        assert body_orientation((0, 0, 30, 100), torso_angle=10.0) == "vertical"
        assert body_orientation((0, 0, 30, 100), torso_angle=70.0) == "horizontal"
        assert body_orientation((0, 0, 30, 100), torso_angle=40.0) == "uncertain"

    def test_moving_average_and_ema(self) -> None:
        assert moving_average([1, 2, 3, 4], 2) == pytest.approx(3.5)
        assert moving_average([], 3) == 0.0
        assert exponential_moving_average(0.0, 10.0) == 10.0
        assert exponential_moving_average(10.0, 0.0, alpha=0.5) == pytest.approx(5.0)

    def test_clamp(self) -> None:
        assert clamp(5.0, 0.0, 1.0) == 1.0
        assert clamp(-1.0, 0.0, 1.0) == 0.0
        assert clamp(0.5, 0.0, 1.0) == 0.5


def _pose(bbox=(100, 100, 200, 300), conf=0.9) -> PersonPose:
    kps = np.full((NUM_KEYPOINTS, 3), conf, dtype=float)
    kps[:, 0] = np.linspace(bbox[0], bbox[2], NUM_KEYPOINTS)
    kps[:, 1] = np.linspace(bbox[1], bbox[3], NUM_KEYPOINTS)
    return PersonPose(track_id=1, keypoints=kps, bbox=bbox)


class TestPersonPose:
    def test_schema_constants(self) -> None:
        assert NUM_KEYPOINTS == 17
        assert len(KEYPOINT_NAMES) == 17
        assert KEYPOINT_NAMES[KP.NOSE] == "nose"

    def test_accessors(self) -> None:
        pose = _pose()
        assert pose.shoulder_center is not None
        assert pose.hip_center is not None
        assert pose.body_center is not None
        assert pose.mean_confidence() == pytest.approx(0.9)

    def test_point_filters_by_confidence(self) -> None:
        pose = _pose(conf=0.1)
        assert pose.point(KP.NOSE, min_confidence=0.3) is None
        assert pose.point(KP.NOSE, min_confidence=0.05) is not None

    def test_normalization_within_unit_square(self) -> None:
        pose = _pose()
        normalized = normalize_keypoints_to_bbox(pose.keypoints, pose.bbox)
        assert normalized[:, 0].min() >= -1e-6
        assert normalized[:, 0].max() <= 1 + 1e-6

    def test_from_coco_array_adds_confidence(self) -> None:
        pose = keypoints_from_coco_array([[10, 20]] * NUM_KEYPOINTS, track_id=4, bbox=(0, 0, 100, 100))
        assert pose.track_id == 4
        assert pose.keypoints[:, 2].min() == 1.0

    def test_visible_keypoint_count(self) -> None:
        assert visible_keypoint_count(_pose(conf=0.5)) == NUM_KEYPOINTS
        assert visible_keypoint_count(_pose(conf=0.1)) == 0

    def test_to_dict_round_shape(self) -> None:
        data = _pose().to_dict()
        assert len(data["keypoints"]) == NUM_KEYPOINTS
        assert data["backend"] == ""
