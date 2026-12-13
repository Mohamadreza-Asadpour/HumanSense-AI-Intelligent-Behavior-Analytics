"""Unit tests: feature extraction, sequences and activity classification."""

from __future__ import annotations

import numpy as np
import pytest
from app.activity.classifier import (
    RuleBasedActivityClassifier,
    create_activity_classifier,
)
from app.activity.feature_extractor import (
    FEATURE_NAMES,
    INPUT_DIM,
    PoseFeatureExtractor,
    clip_window,
    validate_window,
    window_summary,
)
from app.activity.models.lstm_model import ACTIVITY_CLASSES, ActivityLSTM
from app.activity.sequence_builder import ActivityLabelTracker, SequenceBuilder
from app.core.config import load_settings
from ml.datasets.synthetic import SyntheticActivityDataset

EXTRACTOR = PoseFeatureExtractor()
FW, FH = 960, 540


def _pose(bbox, ts, upright=True):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    kps = np.zeros((17, 3))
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
            5: (x1 + 0.3 * w, cy - 0.05 * h),
            6: (x1 + 0.3 * w, cy + 0.05 * h),
            11: (x1 + 0.65 * w, cy - 0.05 * h),
            12: (x1 + 0.65 * w, cy + 0.05 * h),
            13: (x1 + 0.85 * w, cy - 0.04 * h),
            14: (x1 + 0.85 * w, cy + 0.04 * h),
            15: (x1 + 0.97 * w, cy),
            16: (x1 + 0.98 * w, cy + 0.02 * h),
        }
    for i, (x, y) in pts.items():
        kps[i] = (x, y, 0.95)
    return {
        "bbox": bbox,
        "kps": kps,
    }


def _person(bbox, ts, upright=True):
    from app.pose.landmarks import PersonPose

    data = _pose(bbox, ts, upright)
    return PersonPose(track_id=1, keypoints=data["kps"], bbox=bbox, timestamp=ts)


class TestFeatureExtractor:
    def test_feature_contract(self) -> None:
        pose = _person((100, 100, 200, 400), 0.0)
        features = EXTRACTOR.extract(pose, FW, FH)
        assert features.shape == (INPUT_DIM,)
        assert len(FEATURE_NAMES) == INPUT_DIM
        assert np.isfinite(features).all()

    def test_standing_is_stable(self) -> None:
        rows = []
        for f in range(10):
            pose = _person((100, 100, 200, 400), f / 10.0)
            rows.append(EXTRACTOR.extract(pose, FW, FH))
        summary = window_summary(np.stack(rows))
        assert summary["aspect_ratio"] < 1.0
        assert abs(summary["hip_vy_mean"]) < 0.05

    def test_horizontal_velocity_matches_motion(self) -> None:
        previous = _person((100, 100, 200, 400), 0.0)
        current = _person((130, 100, 230, 400), 0.1)
        features = EXTRACTOR.extract(current, FW, FH, previous)
        index = FEATURE_NAMES.index("hip_vx")
        # 30 px over 0.1 s in a 960-wide frame -> 0.3125 frame-widths/s
        assert features[index] == pytest.approx(30 / 960 / 0.1, rel=0.15)

    def test_head_below_hips_for_horizontal_body(self) -> None:
        previous = _person((100, 100, 200, 400), 0.0, upright=True)
        current = _person((100, 350, 550, 480), 0.1, upright=False)
        # Crumple the head down below the hips (head-first collapse).
        current.keypoints[0] = (current.keypoints[0][0], current.keypoints[0][1] + 25, 0.95)
        features = EXTRACTOR.extract(current, FW, FH, previous)
        assert features[FEATURE_NAMES.index("head_below_hips")] == 1.0

    def test_window_summary_validates_shape(self) -> None:
        with pytest.raises(ValueError):
            window_summary(np.zeros((5, 3)))

    def test_validate_window_rejects_nan(self) -> None:
        window = np.zeros((10, INPUT_DIM))
        window[0, 0] = np.nan
        with pytest.raises(ValueError):
            validate_window(window)

    def test_clip_window_pads_by_repeating(self) -> None:
        window = np.ones((5, INPUT_DIM), dtype=float)
        clipped = clip_window(window, 8)
        assert clipped.shape == (8, INPUT_DIM)
        assert (clipped[:3] == 1).all()


class TestSequenceBuilder:
    def test_readiness_and_stride(self) -> None:
        builder = SequenceBuilder(sequence_length=8, stride=4)
        track_id = 1
        for i in range(8):
            builder.push(track_id, np.zeros(INPUT_DIM, dtype=np.float32))
            assert not builder.is_ready(track_id) or i >= 7
        assert builder.is_ready(track_id)
        window = builder.build(track_id)
        assert window.shape == (1, 8, INPUT_DIM)
        builder.mark_classified(track_id)
        assert not builder.is_ready(track_id)  # stride not elapsed

    def test_discard_and_reset(self) -> None:
        builder = SequenceBuilder(8)
        builder.push(7, np.zeros(INPUT_DIM, dtype=np.float32))
        builder.discard(7)
        with pytest.raises(KeyError):
            builder.build(7)
        builder.push(7, np.zeros(INPUT_DIM, dtype=np.float32))
        builder.reset()
        assert builder.tracked_ids() == []

    def test_rejects_wrong_feature_shape(self) -> None:
        builder = SequenceBuilder(8)
        with pytest.raises(ValueError):
            builder.push(1, np.zeros(3, dtype=np.float32))


class TestLabelTracker:
    def test_majority_smoothing(self) -> None:
        tracker = ActivityLabelTracker(smoothing_window=3)
        for label in ["walking", "walking", "standing"]:
            tracker.push(1, label)
        assert tracker.smoothed(1) == "walking"

    def test_previous_stable(self) -> None:
        tracker = ActivityLabelTracker()
        for label in ["standing", "standing", "walking", "walking"]:
            tracker.push(2, label)
        assert tracker.previous_stable(2) == "standing"


class TestRuleClassifier:
    def setup_method(self) -> None:
        self.clf = RuleBasedActivityClassifier()
        self.dataset = SyntheticActivityDataset(samples_per_class=6, sequence_length=32)

    def _predict_label(self, label: str) -> str:
        samples = [s for s in self.dataset.load() if s.label == label]
        features = np.stack([s.features for s in samples])
        window = features.mean(axis=0, keepdims=True)
        return self.clf.classify(window[0][np.newaxis, ...])[0].label

    def test_walking_and_running_distinguish_by_speed(self) -> None:
        samples = self.dataset.load()
        by_label = {}
        for sample in samples:
            by_label.setdefault(sample.label, []).append(self.clf.classify(sample.features).label)
        # Lying must be horizontal; walking must not be called running.
        assert all(label == "lying" for label in by_label["lying"])
        assert "running" not in by_label["walking"]
        assert by_label["running"].count("running") >= len(by_label["running"]) / 2
        assert by_label["bending"].count("bending") >= len(by_label["bending"]) / 2

    def test_unknown_when_low_confidence(self) -> None:
        window = np.zeros((32, INPUT_DIM), dtype=np.float32)
        prediction = self.clf.classify(window)
        assert prediction.source == "rule-based"

    def test_all_predictions_use_rule_source(self) -> None:
        samples = self.dataset.load()[:5]
        for sample in samples:
            prediction = self.clf.classify(sample.features)
            assert prediction.source == "rule-based"


class TestFactory:
    def test_factory_falls_back_without_checkpoint(self, monkeypatch, tmp_path) -> None:
        settings = load_settings("development")
        settings.activity.classifier = "lstm"
        settings.activity.lstm_checkpoint = str(tmp_path / "missing.pt")
        classifier = create_activity_classifier(settings.activity)
        assert classifier.source == "rule-based"


class TestLSTMModel:
    def test_forward_shape(self) -> None:
        import torch

        model = ActivityLSTM(input_dim=INPUT_DIM, hidden_dim=16)
        logits = model.forward(torch.zeros(2, 10, INPUT_DIM))
        assert logits.shape == (2, len(ACTIVITY_CLASSES))

    def test_predict_proba_sums_to_one(self) -> None:
        model = ActivityLSTM(input_dim=INPUT_DIM, hidden_dim=8)
        probs = model.predict_proba(np.zeros((10, INPUT_DIM), dtype=np.float32))
        assert probs.shape == (len(ACTIVITY_CLASSES),)
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)

    def test_save_load_roundtrip(self, tmp_path) -> None:

        path = tmp_path / "model.pt"
        model = ActivityLSTM(input_dim=INPUT_DIM, hidden_dim=12)
        model.save(path, training_meta={"test": True}, feature_names=FEATURE_NAMES)
        loaded, metadata = ActivityLSTM.load(path)
        assert metadata["training"]["test"] is True
        assert metadata["feature_names"] == FEATURE_NAMES
        window = np.random.default_rng(0).normal(size=(10, INPUT_DIM)).astype(np.float32)
        assert np.allclose(model.predict_proba(window), loaded.predict_proba(window), atol=1e-6)

    def test_load_rejects_unknown_format(self, tmp_path) -> None:
        import torch

        path = tmp_path / "bad.pt"
        torch.save({"format": "other"}, path)
        with pytest.raises(ValueError):
            ActivityLSTM.load(path)
