"""Unit tests: anomaly detectors, movement analytics and crowd analysis."""

from __future__ import annotations

import pytest
from app.analytics.movement_analyzer import CameraMovementAggregator, MovementAnalyzer
from app.behavior.anomaly_detector import (
    LABEL_PROLONGED_INACTIVITY,
    AnomalyDetector,
    SuddenAccelerationDetector,
)
from app.core.config import AnomalyConfig, CrowdConfig
from app.crowd.density_analyzer import CrowdDensityAnalyzer
from app.crowd.zone_manager import Zone, ZoneManager, classify_density
from app.tracking.track_manager import TrackedPerson, TrackManager, TrajectoryPoint


def build_track(history_xy: list[tuple[float, float]], frame_stride=0.1) -> TrackedPerson:
    track = TrackedPerson(
        track_id=1,
        bbox=(0, 0, 10, 20),
        confidence=0.9,
        first_seen=0.0,
        last_seen=frame_stride * (len(history_xy) - 1),
        first_frame=0,
        last_frame=len(history_xy) - 1,
    )
    for i, (x, y) in enumerate(history_xy):
        track.trajectory.append(
            TrajectoryPoint(
                frame_id=i,
                timestamp=i * frame_stride,
                center_x=x,
                center_y=y,
                bbox=(x, y, x + 10, y + 20),
                confidence=0.9,
            )
        )
    return track


class TestMovementAnalyzer:
    def test_speed_and_distance(self) -> None:
        analyzer = MovementAnalyzer()
        track = build_track([(100 + 10 * i, 100) for i in range(30)])
        stats = analyzer.update(track, 960, 540, timestamp=2.9)
        assert stats.current_speed_px_per_s == pytest.approx(100.0, rel=0.15)
        assert stats.total_distance > 0
        assert stats.path_efficiency == pytest.approx(1.0, abs=0.05)

    def test_inactivity_accumulates(self) -> None:
        analyzer = MovementAnalyzer()
        track = build_track([(100, 100)] * 12)
        stats = analyzer.update(track, 960, 540, timestamp=1.1)
        assert stats.inactivity_seconds == pytest.approx(1.1, abs=0.05)

    def test_direction_change_detected(self) -> None:
        analyzer = MovementAnalyzer()
        track = build_track([(100, 100)])
        # Feed points one at a time so headings are compared across updates.
        path = [(100 + 10 * i, 100) for i in range(1, 10)]
        path += [(190, 100 - 60 * i) for i in range(1, 10)]
        ts = 0.0
        max_change = 0.0
        for point in path:
            ts += 0.1
            track.trajectory.append(
                TrajectoryPoint(
                    frame_id=int(ts * 10),
                    timestamp=ts,
                    center_x=point[0],
                    center_y=point[1],
                    bbox=(point[0], point[1], point[0] + 10, point[1] + 20),
                    confidence=0.9,
                )
            )
            stats = analyzer.update(track, 960, 540, timestamp=ts)
            if stats.direction_change_deg is not None:
                max_change = max(max_change, stats.direction_change_deg)
        assert max_change > 60

    def test_zone_transitions_counted(self) -> None:
        analyzer = MovementAnalyzer()
        track = build_track([(100, 100)] * 6)
        analyzer.update(track, 960, 540, zones=["z1"], timestamp=0.5)
        stats = analyzer.update(track, 960, 540, zones=["z2"], timestamp=0.6)
        assert stats.zone_transitions >= 2

    def test_aggregator_observes_people(self) -> None:
        analyzer = MovementAnalyzer()
        aggregator = CameraMovementAggregator()
        track = build_track([(100 + 10 * i, 100) for i in range(5)])
        stats = analyzer.update(track, 960, 540, timestamp=0.4)
        aggregator.observe(stats, track)
        assert aggregator.summary()["people_seen"] == 1


class TestAnomalyDetectors:
    def test_sudden_acceleration_fires_on_speed_jump(self) -> None:
        config = AnomalyConfig(speed_window=30, speed_z_threshold=2.5)
        detector = SuddenAccelerationDetector(config)
        analyzer = MovementAnalyzer()
        # Slow steady movement then one very fast frame.
        points = [(100 + 2 * i, 100) for i in range(25)] + [(150 + 60 * i, 100) for i in range(1, 5)]
        track = build_track(points)
        stats = analyzer.update(track, 960, 540, timestamp=2.9)
        signal = detector.evaluate(track, stats, "walking", 2.9)
        assert signal is not None
        assert signal.label == "sudden_motion"
        assert signal.score > 0

    def test_anomaly_facade_respects_cooldown(self) -> None:
        config = AnomalyConfig(speed_window=20, speed_z_threshold=2.0, cooldown_seconds=60.0)
        facade = AnomalyDetector(config)
        analyzer = MovementAnalyzer()
        points = [(100 + 2 * i, 100) for i in range(25)] + [(150 + 60 * i, 100) for i in range(1, 5)]
        track = build_track(points)
        stats = analyzer.update(track, 960, 540, timestamp=2.9)
        first = facade.evaluate(track, stats, "walking", 2.9)
        assert first, "expected at least one anomaly signal"
        stats = analyzer.update(track, 960, 540, timestamp=3.0)
        second = facade.evaluate(track, stats, "walking", 3.0)
        labels_first = {s.label for s in first}
        labels_second = {s.label for s in second}
        assert not (labels_first & labels_second), "cooldown should suppress repeats"

    def test_inactivity_detector_ignores_resting_postures(self) -> None:
        config = AnomalyConfig(inactivity_seconds=5.0)
        facade = AnomalyDetector(config)
        track = build_track([(100, 100)] * 12)
        track.frames_tracked = 25  # detectors require track maturity
        stats = MovementAnalyzer().update(track, 960, 540, timestamp=30.0)
        stats.inactivity_seconds = 40.0
        assert facade.evaluate(track, stats, "lying", 30.0) == []
        signals = facade.evaluate(track, stats, "standing", 30.0)
        assert any(s.label == LABEL_PROLONGED_INACTIVITY for s in signals)

    def test_disabled_facade_returns_nothing(self) -> None:
        facade = AnomalyDetector(AnomalyConfig(), enabled=False)
        track = build_track([(100, 100)] * 5)
        stats = MovementAnalyzer().update(track, 960, 540)
        assert facade.evaluate(track, stats, "standing", 1.0) == []


class TestZones:
    def test_zone_contains_point(self) -> None:
        zone = Zone(id="z", name="Z", polygon=[(0, 0), (10, 0), (10, 10), (0, 10)])
        assert zone.contains(5, 5)
        assert not zone.contains(20, 5)

    def test_zone_manager_occupancy(self) -> None:
        manager = ZoneManager([Zone(id="a", name="A", polygon=[(0, 0), (10, 0), (10, 10), (0, 10)])])
        occupancy = manager.occupancy([(5, 5), (50, 50)])
        assert occupancy["a"] == [0]

    def test_classify_density_thresholds(self) -> None:
        levels = {"low": 3, "medium": 8, "high": 15}
        assert classify_density(1, None, levels) == "low"
        assert classify_density(5, None, levels) == "medium"
        assert classify_density(12, None, levels) == "high"
        assert classify_density(30, None, levels) == "very_high"

    def test_zone_thresholds_override_defaults(self) -> None:
        levels = {"low": 1, "medium": 2, "high": 3}
        assert classify_density(4, {"medium": 5, "high": 9}, levels) == "medium"


class TestCrowdAnalyzer:
    def _settings(self, levels=None):
        return CrowdConfig(density_levels=levels or {"low": 1, "medium": 3, "high": 5})

    def _tracks(self, count, center=(50, 50)):
        manager = TrackManager.__new__(TrackManager)
        return [
            TrackedPerson(
                track_id=i,
                bbox=(center[0], center[1], center[0] + 10, center[1] + 20),
                confidence=0.9,
                first_seen=0.0,
                last_seen=1.0,
                first_frame=0,
                last_frame=1,
            )
            for i in range(count)
        ]

    def test_snapshot_counts_and_levels(self) -> None:
        analyzer = CrowdDensityAnalyzer(self._settings(), "cam")
        snapshot = analyzer.analyze(self._tracks(4), timestamp=1.0)
        assert snapshot.total_count == 4
        assert snapshot.overall_level == "high"  # medium < 4 <= high
        snapshot = analyzer.analyze(self._tracks(2), timestamp=2.0)
        assert snapshot.overall_level == "medium"

    def test_threshold_exceeded_transitions_once(self) -> None:
        analyzer = CrowdDensityAnalyzer(self._settings(), "cam")
        snapshot = analyzer.analyze(self._tracks(6), timestamp=1.0)
        assert analyzer.threshold_exceeded(snapshot) is not None
        snapshot2 = analyzer.analyze(self._tracks(6), timestamp=2.0)
        assert analyzer.threshold_exceeded(snapshot2) is None  # latched
        snapshot3 = analyzer.analyze(self._tracks(1), timestamp=3.0)
        assert analyzer.threshold_exceeded(snapshot3) is None

    def test_history_and_summary(self) -> None:
        analyzer = CrowdDensityAnalyzer(self._settings(), "cam")
        analyzer.analyze(self._tracks(2), timestamp=1.0)
        analyzer.analyze(self._tracks(3), timestamp=2.0)
        assert len(analyzer.history()) == 2
        summary = analyzer.summary()
        assert summary["current_count"] == 3

    def test_zone_breakdown(self) -> None:
        config = CrowdConfig(
            density_levels={"low": 1, "medium": 3, "high": 5},
            zones=[{"id": "a", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}],
        )
        analyzer = CrowdDensityAnalyzer(config, "cam")
        snapshot = analyzer.analyze(self._tracks(2), timestamp=1.0)
        assert snapshot.zones[0].person_count == 2
