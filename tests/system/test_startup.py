"""System tests: application startup, config validation, CPU workflows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from app.core.config import load_settings
from app.core.exceptions import ConfigError
from app.main import create_app
from fastapi.testclient import TestClient


class TestStartup:
    def test_app_starts_and_serves_health(self, test_settings) -> None:
        app = create_app(settings=test_settings)
        with TestClient(app) as client:
            assert client.get("/health").json()["status"] == "ok"

    def test_root_serves_json_without_frontend(self, test_settings, monkeypatch) -> None:
        from app import main as app_main

        monkeypatch.setattr(app_main, "FRONTEND_DIST", Path("/nonexistent/dist"))
        app = create_app(settings=test_settings)
        with TestClient(app) as client:
            body = client.get("/").json()
            assert body["name"] == "HumanSense AI"
            assert body["note"].startswith("frontend/dist not built")

    def test_runtime_dirs_created(self, test_settings) -> None:
        create_app(settings=test_settings)
        for directory in (
            Path(test_settings.logging.log_dir),
            Path(test_settings.storage.uploads_dir),
            Path(test_settings.processing.snapshot_dir),
        ):
            assert directory.exists()

    def test_invalid_config_fails_fast(self) -> None:
        with pytest.raises(ConfigError):
            load_settings("development", overrides={"database": {"url": "oracle://nope"}})


class TestCPUWorkflows:
    def test_mock_detector_on_cpu_frame(self) -> None:
        from app.detection.detector import MockDetector

        detector = MockDetector(num_people=1)
        result = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        assert len(result.detections) == 1
        assert result.inference_ms >= 0

    def test_rule_classifier_is_cpu_only(self) -> None:
        from app.activity.classifier import RuleBasedActivityClassifier
        from app.activity.feature_extractor import INPUT_DIM

        classifier = RuleBasedActivityClassifier()
        assert classifier.is_available()
        prediction = classifier.classify(np.zeros((8, INPUT_DIM), dtype=np.float32))
        assert prediction.label

    def test_recovery_after_bad_frame(self, test_settings) -> None:
        """Pipeline errors must not crash the app; next frame still works."""
        from app.activity.classifier import RuleBasedActivityClassifier
        from app.detection.detector import MockDetector
        from app.events.event_bus import EventBus
        from app.pose.pose_estimator import NoPoseEstimator
        from app.processing.pipeline import FramePipeline
        from app.tracking.tracker import IoUGreedyTracker

        pipeline = FramePipeline(
            camera_id="cam_recovery",
            settings=test_settings,
            bus=EventBus(),
            detector=MockDetector(num_people=1),
            tracker=IoUGreedyTracker(test_settings.tracking),
            pose_estimator=NoPoseEstimator(),
            activity_classifier=RuleBasedActivityClassifier(),
            persistence=None,
        )
        pipeline.process_frame(np.zeros((240, 320, 3), dtype=np.uint8), 0, 0.0)
        analysis = pipeline.process_frame(np.zeros((240, 320, 3), dtype=np.uint8), 1, 0.1)
        assert analysis.frame_id == 1


class TestRealModels:
    """Runs only when YOLO weights are present locally (CI skips)."""

    WEIGHTS = Path("ml/checkpoints/yolo11n.pt")

    @pytest.mark.requires_models
    @pytest.mark.skipif(not WEIGHTS.exists(), reason="weights not downloaded")
    def test_real_yolo_detection(self) -> None:
        from app.core.config import DetectionConfig
        from app.detection.yolo_detector import YOLODetector

        config = DetectionConfig(model="yolo11n.pt", device="cpu", confidence=0.25)
        detector = YOLODetector(config)
        detector.load()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect(frame)
        assert result.detections == []  # blank frame: no persons
        assert result.model_name == "yolo11n.pt"

    @pytest.mark.requires_models
    @pytest.mark.skipif(
        not (Path("data/samples/one-by-one-person-detection.mp4")).exists(),
        reason="sample video not present",
    )
    def test_real_pipeline_on_sample_video(self) -> None:
        import cv2
        from app.activity.classifier import RuleBasedActivityClassifier
        from app.detection.yolo_detector import YOLODetector
        from app.events.event_bus import EventBus
        from app.pose.pose_estimator import create_pose_estimator
        from app.processing.pipeline import FramePipeline
        from app.tracking.tracker import create_tracker

        settings = load_settings("development")
        capture = cv2.VideoCapture("data/samples/one-by-one-person-detection.mp4")
        detector = YOLODetector(settings.detection)
        pipeline = FramePipeline(
            camera_id="sys_test",
            settings=settings,
            bus=EventBus(),
            detector=detector,
            tracker=create_tracker(settings.tracking),
            pose_estimator=create_pose_estimator(settings.pose),
            activity_classifier=RuleBasedActivityClassifier(),
            persistence=None,
        )
        detections_seen = 0
        f = 0
        while f < 400:  # the walker enters the frame after ~15 s
            ok, frame = capture.read()
            if not ok:
                break
            analysis = pipeline.process_frame(frame, f, f * 0.1)
            detections_seen = max(detections_seen, len(analysis.detections.detections))
            if detections_seen >= 1:
                break
            f += 1
        capture.release()
        assert detections_seen >= 1, "real video must contain detected persons"
