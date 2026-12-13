"""Model manager, YOLO detector/pose backends (mocked), and logging setup.

Ultralytics/MediaPipe/torch are never invoked for real: fake result objects
mirror the attribute surface the wrappers consume.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from app.core.config import DetectionConfig, PoseConfig
from app.core.exceptions import ModelLoadError
from app.core.logging import JsonFormatter, build_console_formatter, get_logger, setup_logging
from app.detection.model_manager import (
    LoadedModel,
    ModelManager,
    _resolve_device,
    configure_default_manager,
    default_manager,
)
from app.detection.yolo_detector import YOLODetector
from app.pose.geometry import bbox_iou
from app.pose.landmarks import NUM_KEYPOINTS
from app.pose.pose_estimator import (
    MediaPipePoseEstimator,
    NoPoseEstimator,
    PoseEstimationResult,
    YoloPoseEstimator,
    create_pose_estimator,
    poses_for_detections,
)

# --------------------------------------------------------------------------- #
# Fake ultralytics surface
# --------------------------------------------------------------------------- #


class _Array:
    """Mimics torch tensors: .cpu().numpy()"""

    def __init__(self, value: np.ndarray) -> None:
        self._value = value

    def cpu(self) -> _Array:
        return self

    def numpy(self) -> np.ndarray:
        return self._value

    def tolist(self) -> list:
        return self._value.tolist()


class FakeDetBoxes:
    """Detector-style access: per-index boxes.xyxy[i].tolist(), boxes.conf[i]."""

    def __init__(self, xyxy: list[list[float]], confs: list[float]) -> None:
        self.xyxy = [_Array(np.array(row, dtype=float)) for row in xyxy]
        self.conf = confs

    def __len__(self) -> int:
        return len(self.conf)


class FakePoseBoxes:
    """Pose-style access: whole-tensor boxes.xyxy.cpu().numpy()."""

    def __init__(self, xyxy: list[list[float]]) -> None:
        self.xyxy = _Array(np.array(xyxy, dtype=float))

    def __len__(self) -> int:
        return len(self.xyxy._value)


class FakeKpObject:
    def __init__(self, xy: np.ndarray, conf: np.ndarray | None) -> None:
        self.xy = _Array(xy)
        self.conf = _Array(conf) if conf is not None else None


class FakeDetResult:
    def __init__(self, boxes: FakeDetBoxes) -> None:
        self.boxes = boxes


class FakePoseResult:
    def __init__(self, boxes: FakeDetBoxes, keypoints: FakeKpObject) -> None:
        self.boxes = boxes
        self.keypoints = keypoints


class FakeYoloModel:
    """Records predict() kwargs; returns preloaded fake results."""

    def __init__(self, results) -> None:
        self.results = results
        self.last_kwargs: dict | None = None

    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        return self.results


class ExplodingModel:
    def predict(self, **kwargs):
        raise RuntimeError("cuda exploded")


def person_result(conf: float = 0.9) -> list:
    boxes = FakePoseBoxes(xyxy=[[10.0, 20.0, 50.0, 120.0]])
    kpts = np.full((1, NUM_KEYPOINTS, 2), 30.0)
    kpts_conf = np.full((1, NUM_KEYPOINTS), 0.9)
    return [FakePoseResult(boxes, FakeKpObject(kpts, kpts_conf))]


# --------------------------------------------------------------------------- #
# Device resolution + model manager
# --------------------------------------------------------------------------- #


class TestDeviceResolution:
    def test_explicit_device_is_honored(self) -> None:
        assert _resolve_device("cpu") == "cpu"
        assert _resolve_device("cuda:1", task="detect") == "cuda:1"

    def test_auto_resolves_to_cpu_without_hardware(self, monkeypatch) -> None:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False, raising=False)
        assert _resolve_device("auto") == "cpu"


class TestModelManager:
    def test_load_caches_per_reference_and_task(self, monkeypatch) -> None:
        manager = ModelManager(device="cpu")
        sentinel = object()
        calls: list[tuple[str, str]] = []

        def fake_load(ref, task, device="auto"):
            calls.append((str(ref), task))
            return sentinel, "cpu"

        monkeypatch.setattr("app.detection.model_manager._load_ultralytics_model", fake_load)
        model_a, device_a = manager.load_model("fake.pt", task="detect")
        model_b, device_b = manager.load_model("fake.pt", task="detect")
        assert model_a is sentinel and model_b is sentinel
        assert device_a == device_b == "cpu"
        assert calls == [("fake.pt", "detect")]  # second call hit the cache

    def test_same_reference_different_task_not_shared(self, monkeypatch) -> None:
        manager = ModelManager(device="cpu")
        monkeypatch.setattr(
            "app.detection.model_manager._load_ultralytics_model",
            lambda ref, task, device="auto": (object(), "cpu"),
        )
        detect_model, _ = manager.load_model("fake.pt", task="detect")
        pose_model, _ = manager.load_model("fake.pt", task="pose")
        assert detect_model is not pose_model
        stats = manager.stats()
        assert len(stats["loaded_models"]) == 2
        assert stats["requested_device"] == "cpu"
        assert stats["resolved_device"] == "cpu"

    def test_load_failure_raises_model_load_error(self, monkeypatch) -> None:
        manager = ModelManager(device="cpu")

        def boom(ref, task, device="auto"):
            raise ValueError("corrupted weights")

        monkeypatch.setattr("app.detection.model_manager._load_ultralytics_model", boom)
        with pytest.raises(ModelLoadError, match="Failed to load model"):
            manager.load_model("bad.pt", task="detect")

    def test_real_missing_weights_raise(self) -> None:
        manager = ModelManager(device="cpu")
        with pytest.raises(ModelLoadError):
            manager.load_model("definitely-not-a-real-weights-file-xyz.pt", task="detect")

    def test_invalidate_all_and_single(self, monkeypatch) -> None:
        manager = ModelManager(device="cpu")
        monkeypatch.setattr(
            "app.detection.model_manager._load_ultralytics_model",
            lambda ref, task, device="auto": (object(), "cpu"),
        )
        manager.load_model("a.pt", task="detect")
        manager.load_model("b.pt", task="pose")
        manager.invalidate("a.pt")
        assert len(manager.stats()["loaded_models"]) == 1
        manager.invalidate()
        assert manager.stats()["loaded_models"] == []

    def test_loaded_model_dataclass_defaults(self) -> None:
        loaded = LoadedModel(model=object(), task="detect", device="cpu", reference="x", load_ms=1.0)
        assert loaded.loaded_at > 0

    def test_default_manager_singleton(self) -> None:
        configured = configure_default_manager("cpu")
        assert default_manager() is configured
        assert configured.device == "cpu"


# --------------------------------------------------------------------------- #
# YOLODetector with a mocked model
# --------------------------------------------------------------------------- #


class TestYoloDetector:
    def _detector(self, tmp_path, model=None) -> YOLODetector:
        config = DetectionConfig(weights_dir=str(tmp_path / "weights"))
        detector = YOLODetector(config)
        detector._model = model
        detector._device = "cpu"
        return detector

    def test_detect_parses_person_boxes(self, tmp_path) -> None:
        fake = FakeYoloModel([FakeDetResult(FakeDetBoxes([[10, 20, 50, 120]], [0.87]))])
        detector = self._detector(tmp_path, fake)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = detector.detect(frame)
        assert len(result.detections) == 1
        det = result.detections[0]
        assert det.bbox == (10.0, 20.0, 50.0, 120.0)
        assert det.confidence == pytest.approx(0.87)
        assert det.class_name == "person"
        assert result.frame_width == 320 and result.frame_height == 240
        assert result.model_name == detector.model_name
        assert detector.is_loaded
        # inference kwargs honor the config
        assert fake.last_kwargs["classes"] == [0]
        assert fake.last_kwargs["device"] == "cpu"

    def test_detect_empty_result(self, tmp_path) -> None:
        detector = self._detector(tmp_path, FakeYoloModel([]))
        result = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        assert result.detections == []

    def test_detect_failure_wraps_in_model_load_error(self, tmp_path) -> None:
        detector = self._detector(tmp_path, ExplodingModel())
        with pytest.raises(ModelLoadError, match="YOLO inference failed"):
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_load_uses_local_weights_when_present(self, tmp_path, monkeypatch) -> None:
        weights_dir = tmp_path / "weights"
        weights_dir.mkdir()
        (weights_dir / "yolo11n.pt").write_bytes(b"fake")
        config = DetectionConfig(weights_dir=str(weights_dir))
        seen: dict = {}

        def fake_load(ref, task, device="auto"):
            seen["ref"] = str(ref)
            return FakeYoloModel([]), "cpu"

        monkeypatch.setattr("app.detection.yolo_detector._load_ultralytics_model", fake_load)
        detector = YOLODetector(config)
        detector.load()
        assert seen["ref"].endswith("yolo11n.pt")
        assert detector.is_loaded

    def test_load_falls_back_to_model_name_without_weights(self, tmp_path, monkeypatch) -> None:
        config = DetectionConfig(weights_dir=str(tmp_path / "empty"))
        seen: dict = {}

        def fake_load(ref, task, device="auto"):
            seen["ref"] = str(ref)
            return FakeYoloModel([]), "cpu"

        monkeypatch.setattr("app.detection.yolo_detector._load_ultralytics_model", fake_load)
        detector = YOLODetector(config)
        detector.load()
        assert seen["ref"] == config.model

    def test_load_via_manager(self, tmp_path) -> None:
        config = DetectionConfig(weights_dir=str(tmp_path / "empty"))

        class StubManager(ModelManager):
            def load_model(self, ref, task):
                return FakeYoloModel([]), "cpu"

        detector = YOLODetector(config, model_manager=StubManager())
        detector.load()
        assert detector.is_loaded


# --------------------------------------------------------------------------- #
# Pose estimators with mocked backends
# --------------------------------------------------------------------------- #


class TestYoloPoseEstimator:
    def _estimator(self, tmp_path, model) -> YoloPoseEstimator:
        estimator = YoloPoseEstimator(PoseConfig())
        estimator._model = model
        estimator._device = "cpu"
        return estimator

    def test_estimate_builds_poses_and_matches_tracks(self, tmp_path) -> None:
        estimator = self._estimator(tmp_path, FakeYoloModel(person_result()))
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = estimator.estimate(frame, tracked_boxes=[((9.0, 19.0, 51.0, 121.0), 7)])
        assert result.backend == "yolo-pose"
        assert len(result.poses) == 1
        pose = result.poses[0]
        assert pose.track_id == 7  # IoU 1.0 with the tracked box
        assert pose.keypoints.shape == (NUM_KEYPOINTS, 3)
        assert pose.keypoints[:, 2].min() > 0.5
        assert pose.keypoints_normalized is not None
        payload = result.to_dict()
        assert payload["backend"] == "yolo-pose"
        assert len(payload["poses"]) == 1

    def test_estimate_unmatched_pose_gets_minus_one(self, tmp_path) -> None:
        estimator = self._estimator(tmp_path, FakeYoloModel(person_result()))
        result = estimator.estimate(
            np.zeros((240, 320, 3), dtype=np.uint8),
            tracked_boxes=[((200.0, 200.0, 260.0, 320.0), 3)],
        )
        assert result.poses[0].track_id == -1

    def test_estimate_without_tracked_boxes(self, tmp_path) -> None:
        estimator = self._estimator(tmp_path, FakeYoloModel(person_result()))
        result = estimator.estimate(np.zeros((240, 320, 3), dtype=np.uint8))
        assert result.poses[0].track_id == -1

    def test_confidence_none_falls_back_to_ones(self, tmp_path) -> None:
        boxes = FakePoseBoxes([[10, 20, 50, 120]])
        kpts = np.full((1, NUM_KEYPOINTS, 2), 30.0)
        fake = FakeYoloModel([FakePoseResult(boxes, FakeKpObject(kpts, None))])
        estimator = self._estimator(tmp_path, fake)
        result = estimator.estimate(np.zeros((240, 320, 3), dtype=np.uint8))
        assert result.poses[0].keypoints[:, 2].min() == pytest.approx(1.0)

    def test_empty_boxes_returns_no_poses(self, tmp_path) -> None:
        estimator = self._estimator(tmp_path, FakeYoloModel([]))
        result = estimator.estimate(np.zeros((64, 64, 3), dtype=np.uint8))
        assert result.poses == []

    def test_inference_failure_wrapped(self, tmp_path) -> None:
        estimator = self._estimator(tmp_path, ExplodingModel())
        with pytest.raises(ModelLoadError, match="YOLO-pose inference failed"):
            estimator.estimate(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_load_with_stub_manager(self) -> None:
        class StubManager(ModelManager):
            def load_model(self, ref, task):
                assert task == "pose"
                return FakeYoloModel([]), "cpu"

        estimator = YoloPoseEstimator(PoseConfig(), model_manager=StubManager())
        estimator.load()
        assert estimator.is_loaded and estimator.backend == "yolo-pose"

    def test_load_missing_without_manager_goes_to_shared_loader(self, monkeypatch) -> None:
        seen: dict = {}

        def fake_load(ref, task, device="auto"):
            seen["task"] = task
            return FakeYoloModel([]), "cpu"

        monkeypatch.setattr("app.detection.model_manager._load_ultralytics_model", fake_load)
        estimator = YoloPoseEstimator(PoseConfig(weights_dir="definitely/missing"))
        estimator.load()
        assert seen["task"] == "pose"


class TestMediaPipePoseEstimator:
    def test_load_without_mediapipe_raises_helpful_error(self) -> None:
        try:
            import mediapipe  # noqa: F401
        except ImportError:
            estimator = MediaPipePoseEstimator(PoseConfig())
            with pytest.raises(ModelLoadError, match="mediapipe is not installed"):
                estimator.load()
        else:
            pytest.skip("mediapipe installed in this environment")

    def test_estimate_before_load_triggers_load(self) -> None:
        pytest.importorskip("mediapipe", reason="MediaPipe optional dependency is not installed")

        estimator = MediaPipePoseEstimator(PoseConfig())

        result = estimator.estimate(np.zeros((64, 64, 3), dtype=np.uint8))

        assert estimator.is_loaded
        assert result.backend == "mediapipe"
        assert result.poses == []

    def test_estimate_with_fake_mediapipe(self, tmp_path) -> None:
        class FakeLandmark:
            def __init__(self, x, y, visibility) -> None:
                self.x, self.y, self.visibility = x, y, visibility

        class FakeLandmarks:
            def __init__(self) -> None:
                self.landmark = [FakeLandmark(0.5, 0.5, 0.95) for _ in range(33)]

        class FakeProcessResult:
            pose_landmarks = FakeLandmarks()

        class FakePose:
            def process(self, rgb):
                return FakeProcessResult()

        estimator = MediaPipePoseEstimator(PoseConfig())
        estimator._pose = FakePose()
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        result = estimator.estimate(frame, tracked_boxes=[((10, 10, 90, 190), 5)])
        assert result.backend == "mediapipe"
        pose = result.poses[0]
        assert pose.track_id == 5
        assert pose.keypoints[0, 2] == pytest.approx(0.95)
        # landmark (0.5, 0.5) of the crop (10..90, 10..190) maps to ~ (50, 100)
        assert pose.keypoints[0, 0] == pytest.approx(50.0, abs=1.5)
        assert pose.keypoints[0, 1] == pytest.approx(100.0, abs=1.5)

    def test_estimate_no_landmark_skips(self) -> None:
        class FakeProcessResult:
            pose_landmarks = None

        class FakePose:
            def process(self, rgb):
                return FakeProcessResult()

        estimator = MediaPipePoseEstimator(PoseConfig())
        estimator._pose = FakePose()
        result = estimator.estimate(
            np.zeros((100, 100, 3), dtype=np.uint8), tracked_boxes=[((10, 10, 90, 90), 1)]
        )
        assert result.poses == []

    def test_out_of_bounds_crop_is_clamped(self) -> None:
        class FakeProcessResult:
            pose_landmarks = None

        class FakePose:
            def process(self, rgb):
                assert rgb.shape[0] > 0 and rgb.shape[1] > 0  # clamped, non-empty
                return FakeProcessResult()

        estimator = MediaPipePoseEstimator(PoseConfig())
        estimator._pose = FakePose()
        result = estimator.estimate(
            np.zeros((100, 100, 3), dtype=np.uint8),
            tracked_boxes=[((-50.0, -50.0, 500.0, 500.0), 2)],
        )
        assert result.poses == []  # clamped crop processed, no landmarks found


class TestPoseFactoryAndHelpers:
    def test_factory_backends(self) -> None:
        assert isinstance(create_pose_estimator(PoseConfig(backend="none")), NoPoseEstimator)
        assert isinstance(create_pose_estimator(PoseConfig(backend="yolo-pose")), YoloPoseEstimator)
        assert isinstance(create_pose_estimator(PoseConfig(backend="mediapipe")), MediaPipePoseEstimator)

    def test_no_pose_estimator(self) -> None:
        estimator = NoPoseEstimator()
        assert estimator.is_loaded
        estimator.load()
        result = estimator.estimate(np.zeros((64, 64, 3), dtype=np.uint8))
        assert result.backend == "none" and result.poses == []
        estimator.warmup()  # must not raise

    def test_poses_for_detections_counts_matches(self, tmp_path) -> None:
        estimator = YoloPoseEstimator(PoseConfig())
        estimator._model = FakeYoloModel(person_result())
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = estimator.estimate(frame, tracked_boxes=[((10.0, 20.0, 50.0, 120.0), 4)])
        from app.detection.detector import Detection

        detections = [Detection(bbox=(10, 20, 50, 120), confidence=0.9, class_id=0, class_name="person")]
        assert poses_for_detections(result, detections) == 1

    def test_bbox_iou_known_values(self) -> None:
        assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
        assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
        # half overlap
        assert bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1.0 / 3.0)

    def test_pose_result_defaults(self) -> None:
        result = PoseEstimationResult()
        assert result.poses == [] and result.inference_ms == 0.0 and result.backend == ""


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


class TestLogging:
    def test_setup_logging_console_only(self) -> None:
        logger = setup_logging(rotating_file=False)
        assert logger.name == "humansense"
        assert len(logger.handlers) == 1
        assert logger.propagate is False

    def test_setup_logging_with_rotating_file(self, tmp_path) -> None:
        logger = setup_logging(log_dir=tmp_path / "logs", rotating_file=True)
        assert len(logger.handlers) == 2
        logger.info("hello file")
        for handler in logger.handlers:
            handler.flush()
        assert (tmp_path / "logs" / "humansense.log").exists()

    def test_setup_logging_is_idempotent(self, tmp_path) -> None:
        setup_logging(log_dir=tmp_path, rotating_file=False)
        logger = setup_logging(log_dir=tmp_path, rotating_file=False)
        assert len(logger.handlers) == 1  # replaced, not duplicated

    def test_json_formatter_payload_and_extras(self) -> None:
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="humansense.detection",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="loaded %s",
            args=("yolo",),
            exc_info=None,
        )
        record.track_id = 3
        payload = json.loads(formatter.format(record))
        assert payload["message"] == "loaded yolo"
        assert payload["level"] == "INFO"
        assert payload["logger"] == "humansense.detection"
        assert payload["track_id"] == 3
        assert "timestamp" in payload

    def test_json_formatter_includes_exception(self) -> None:
        formatter = JsonFormatter()
        try:
            raise ValueError("boom")
        except ValueError:
            import sys

            record = logging.LogRecord(
                name="x",
                level=logging.ERROR,
                pathname=__file__,
                lineno=1,
                msg="failed",
                args=(),
                exc_info=sys.exc_info(),
            )
        payload = json.loads(formatter.format(record))
        assert "boom" in payload["exception"]

    def test_console_formatter_variants(self) -> None:
        plain = build_console_formatter(False)
        assert isinstance(plain, logging.Formatter)
        assert isinstance(build_console_formatter(True), JsonFormatter)

    def test_get_logger_namespacing(self) -> None:
        assert get_logger("detection").name == "humansense.detection"
        assert get_logger("humansense.pose").name == "humansense.pose"
        assert get_logger("humansense").name == "humansense"
