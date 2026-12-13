"""Integration: the full frame pipeline with mock models (no weights needed)."""

from __future__ import annotations

import numpy as np
import pytest
from app.activity.classifier import RuleBasedActivityClassifier
from app.database.repositories.analytics_repository import Repositories
from app.database.session import Database
from app.detection.detector import Detection, MockDetector, ScriptedDetector
from app.events.event_bus import EventBus
from app.pose.pose_estimator import NoPoseEstimator
from app.processing.persistence import PipelinePersistence
from app.processing.pipeline import FramePipeline
from app.tracking.tracker import IoUGreedyTracker


@pytest.fixture()
def bus_and_repos(test_settings):
    bus = EventBus()
    db = Database(test_settings)
    db.create_all()
    repos = Repositories(db)
    return bus, repos, db


def make_pipeline(test_settings, bus, repos, detector=None) -> FramePipeline:

    settings = test_settings
    return FramePipeline(
        camera_id="cam_test",
        settings=settings,
        bus=bus,
        detector=detector or MockDetector(num_people=2),
        tracker=IoUGreedyTracker(settings.tracking),
        pose_estimator=NoPoseEstimator(),
        activity_classifier=RuleBasedActivityClassifier(),
        persistence=PipelinePersistence(repos),
        session_id="sess_1",
    )


class TestPipelineWithMockModels:
    def test_processes_frames_tracks_and_events(self, test_settings, bus_and_repos) -> None:
        bus, repos, db = bus_and_repos
        pipeline = make_pipeline(test_settings, bus, repos)
        events_seen = []
        bus.subscribe(events_seen.append)

        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        analysis = None
        for f in range(30):
            analysis = pipeline.process_frame(frame, f, f * 0.1)
        assert analysis is not None
        assert len(analysis.tracks) == 2  # mock detector always finds 2 people
        assert analysis.metrics["people_count"] == 2
        assert analysis.metrics["total_ms"] >= 0
        assert analysis.annotated_frame is not None
        assert analysis.annotated_frame.shape == frame.shape

        event_types = {e.event_type.value for e in events_seen}
        assert "person_detected" in event_types

    def test_crowd_snapshot_and_persistence(self, test_settings, bus_and_repos) -> None:
        bus, repos, db = bus_and_repos
        pipeline = make_pipeline(test_settings, bus, repos)
        for f in range(5):
            pipeline.process_frame(np.zeros((540, 960, 3), dtype=np.uint8), f, f * 0.1)
        assert pipeline.crowd_analyzer.summary()["current_count"] == 2
        # Crowd snapshots persist at the configured interval.
        assert len(pipeline.crowd_analyzer.history()) == 5

    def test_latency_summary_present(self, test_settings, bus_and_repos) -> None:
        bus, repos, db = bus_and_repos
        pipeline = make_pipeline(test_settings, bus, repos)
        pipeline.process_frame(np.zeros((540, 960, 3), dtype=np.uint8), 0, 0.0)
        summary = pipeline.latency_summary()
        assert "detection" in summary and "total" in summary

    def test_zero_detections_skips_pose(self, test_settings, bus_and_repos) -> None:
        bus, repos, db = bus_and_repos
        empty = ScriptedDetector([[], [], []])
        pipeline = make_pipeline(test_settings, bus, repos, detector=empty)
        for f in range(3):
            analysis = pipeline.process_frame(np.zeros((480, 640, 3), dtype=np.uint8), f, f * 0.1)
        assert analysis.tracks == []
        assert analysis.poses == []
        assert analysis.crowd.total_count == 0

    def test_scripted_person_detected_event_once_per_track(self, test_settings, bus_and_repos) -> None:
        bus, repos, db = bus_and_repos
        scripted = ScriptedDetector(
            [
                [Detection(bbox=(100, 100, 160, 300), confidence=0.9)],
                [Detection(bbox=(102, 100, 162, 300), confidence=0.9)],
                [Detection(bbox=(104, 100, 164, 300), confidence=0.9)],
            ]
        )
        pipeline = make_pipeline(test_settings, bus, repos, detector=scripted)
        events: list = []
        bus.subscribe(events.append)
        for f in range(3):
            pipeline.process_frame(np.zeros((480, 640, 3), dtype=np.uint8), f, f * 0.1)
        person_events = [e for e in events if e.event_type.value == "person_detected"]
        assert len(person_events) == 1  # cooldown suppresses repeats

    def test_shutdown_persists_track_summaries(self, test_settings, bus_and_repos) -> None:
        bus, repos, db = bus_and_repos
        scripted = ScriptedDetector(
            [
                [Detection(bbox=(100, 100, 160, 300), confidence=0.9)],
                [Detection(bbox=(102, 100, 162, 300), confidence=0.9)],
            ]
        )
        pipeline = make_pipeline(test_settings, bus, repos, detector=scripted)
        for f in range(2):
            pipeline.process_frame(np.zeros((540, 960, 3), dtype=np.uint8), f, f * 0.1)
        # ScriptedDetector returns [] past its script: the track expires
        # after track_buffer (30) missed frames.
        for f in range(2, 40):
            pipeline.process_frame(np.zeros((540, 960, 3), dtype=np.uint8), f, f * 0.1)
        pipeline.shutdown()
        assert len(pipeline.track_manager.finished_tracks) >= 1

    def test_frame_analysis_to_dict_round_trip(self, test_settings, bus_and_repos) -> None:
        import json

        bus, repos, db = bus_and_repos
        pipeline = make_pipeline(test_settings, bus, repos)
        analysis = pipeline.process_frame(np.zeros((540, 960, 3), dtype=np.uint8), 0, 0.0)
        data = analysis.to_dict()
        json.dumps(data)  # must be JSON-serializable for WS/API consumers
        assert data["camera_id"] == "cam_test"
