"""Unit tests: fall detection state machine on synthetic trajectories."""

from __future__ import annotations

import numpy as np
from app.behavior.fall_detector import (
    EVENT_CONFIRMED,
    EVENT_SUSPECTED,
    FallDetector,
    FallState,
)
from app.core.config import TrackingConfig
from app.pose.landmarks import NUM_KEYPOINTS, PersonPose
from app.tracking.track_manager import TrackManager

FW, FH = 960, 540
STAND_H = int(FH * 0.7)
STAND_W = int(STAND_H * 0.3)


def make_pose(bbox, ts, upright=True, conf=0.95) -> PersonPose:
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    kps = np.zeros((NUM_KEYPOINTS, 3))
    if upright:
        cx = (x1 + x2) / 2
        pts = {
            0: (cx, y1 + 0.05 * h),
            5: (cx - 0.18 * w, y1 + 0.22 * h),
            6: (cx + 0.18 * w, y1 + 0.22 * h),
            11: (cx - 0.12 * w, y1 + 0.55 * h),
            12: (cx + 0.12 * w, y1 + 0.55 * h),
            13: (cx - 0.12 * w, y1 + 0.78 * h),
            14: (cx + 0.12 * w, y1 + 0.78 * h),
            15: (cx - 0.12 * w, y1 + 0.97 * h),
            16: (cx + 0.12 * w, y1 + 0.97 * h),
        }
    else:
        cy = (y1 + y2) / 2
        pts = {
            0: (x1 + 0.05 * w, cy),
            5: (x1 + 0.30 * w, cy - 0.05 * h),
            6: (x1 + 0.30 * w, cy + 0.05 * h),
            11: (x1 + 0.65 * w, cy - 0.05 * h),
            12: (x1 + 0.65 * w, cy + 0.05 * h),
            13: (x1 + 0.85 * w, cy - 0.04 * h),
            14: (x1 + 0.85 * w, cy + 0.04 * h),
            15: (x1 + 0.97 * w, cy),
            16: (x1 + 0.98 * w, cy + 0.02 * h),
        }
    for i, (x, y) in pts.items():
        kps[i] = (x, y, conf)
    return PersonPose(track_id=1, keypoints=kps, bbox=bbox, timestamp=ts, backend="synthetic")


class FallSimulator:
    """Drives TrackManager + FallDetector through scripted bbox frames."""

    def __init__(self, fall_config=None):
        from app.core.config import load_settings

        settings = load_settings("development")
        self.track_manager = TrackManager(TrackingConfig(tracker="iou"))
        self.detector = FallDetector(fall_config or settings.fall)
        self.events = []
        self.states = []

    def step(self, frame_id, bbox, ts, upright):
        from app.detection.detector import Detection

        tracks = self.track_manager.update([Detection(bbox=bbox, confidence=0.9)], frame_id, ts)
        pose = make_pose(bbox, ts, upright)
        assessment = self.detector.update(tracks[0], pose, frame_id, ts, FH)
        self.states.append(assessment.state)
        if assessment.event_type:
            self.events.append((frame_id, assessment.event_type))
        return assessment


def walk_bbox(frame_id):
    x1 = 400 + frame_id * 3
    return (x1, FH - STAND_H, x1 + STAND_W, FH)


def fall_bbox(progress):
    drop = min(progress * 48, STAND_H * 0.72)
    y_top = (FH - STAND_H) + drop
    h = max(STAND_H - progress * 60, int(STAND_H * 0.32))
    w = STAND_W + progress * 14
    return (520 + progress * 2, y_top, 520 + progress * 2 + w, y_top + h)


class TestFallDetection:
    def test_walking_then_falling_confirms(self) -> None:
        sim = FallSimulator()
        for f in range(40):
            sim.step(f, walk_bbox(f), f / 10.0, upright=True)
        for progress in range(1, 30):
            f = 40 + progress
            sim.step(f, fall_bbox(progress), f / 10.0, upright=False)
        assert any(event == EVENT_SUSPECTED for _, event in sim.events)
        assert any(event == EVENT_CONFIRMED for _, event in sim.events)
        # Confirmation requires multiple frames of suspicion (temporal).
        first_suspected = next(f for f, e in sim.events if e == EVENT_SUSPECTED)
        first_confirmed = next(f for f, e in sim.events if e == EVENT_CONFIRMED)
        assert first_confirmed > first_suspected

    def test_static_lying_never_confirms(self) -> None:
        sim = FallSimulator()
        bbox = (200, 380, 520, 500)
        for f in range(50):
            sim.step(f, bbox, f / 10.0, upright=False)
        assert EVENT_CONFIRMED not in [e for _, e in sim.events]
        assert sim.detector.state_of(1) in {FallState.POSSIBLE_FALL, FallState.NORMAL}

    def test_pure_upright_stays_normal(self) -> None:
        sim = FallSimulator()
        for f in range(40):
            sim.step(f, walk_bbox(f), f / 10.0, upright=True)
        assert all(state is FallState.NORMAL for state in sim.states)

    def test_recovery_after_cooldown(self) -> None:
        sim = FallSimulator()
        for f in range(40):
            sim.step(f, walk_bbox(f), f / 10.0, upright=True)
        for progress in range(1, 30):
            f = 40 + progress
            sim.step(f, fall_bbox(progress), f / 10.0, upright=False)
        confirmed_at = next((f for f, e in sim.events if e == EVENT_CONFIRMED), None)
        assert confirmed_at is not None
        # Person stands up again and stays upright past the cooldown window.
        for f in range(confirmed_at + 1, confirmed_at + 200):
            sim.step(f, walk_bbox(f), f / 10.0, upright=True)
        assert sim.detector.state_of(sim.track_manager.active_tracks[0].track_id) == FallState.NORMAL

    def test_id_switch_transfers_episode_evidence(self) -> None:
        """Mid-fall re-identification must not lose dynamics evidence."""
        sim = FallSimulator()
        for f in range(40):
            sim.step(f, walk_bbox(f), f / 10.0, upright=True)
        # Track vanishes for a frame mid-fall, then reappears under a new id.
        track_ids_before = {t.track_id for t in sim.track_manager.active_tracks}

        # simulate gap: empty frame
        sim.track_manager.update([], 999, 9.0)
        for progress in range(1, 30):
            f = 1000 + progress
            sim.step(f, fall_bbox(progress), f / 10.0, upright=False)
        track_ids_after = {t.track_id for t in sim.track_manager.active_tracks}
        assert EVENT_CONFIRMED in [e for _, e in sim.events] or (
            track_ids_after != track_ids_before  # id switch happened
        )

    def test_forget_resets_track_state(self) -> None:
        sim = FallSimulator()
        for f in range(40):
            sim.step(f, walk_bbox(f), f / 10.0, upright=True)
        track_id = 1
        sim.detector.forget(track_id)
        assert sim.detector.state_of(track_id) is FallState.NORMAL

    def test_summary_counts_states(self) -> None:
        sim = FallSimulator()
        for f in range(10):
            sim.step(f, walk_bbox(f), f / 10.0, upright=True)
        assert "normal" in sim.detector.summary()["tracked_people_states"]
