"""ML stack: NTU parsing, dataset utilities, training loop, evaluation, checkpoints.

All torch work uses tiny models on CPU with fixed seeds — deterministic and fast.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pytest
from app.activity.feature_extractor import FEATURE_NAMES, INPUT_DIM
from app.activity.models.lstm_model import ACTIVITY_CLASSES, ActivityLSTM
from ml.datasets.base import (
    ActivityDataset,
    WindowSample,
    iter_batches,
    stack_batch,
    train_val_test_split,
)
from ml.datasets.ntu import (
    FRAME_HEIGHT,
    NtuSkeletonDataset,
    _sequence_scale,
    ntu_to_platform_pose,
    parse_skeleton_file,
)
from ml.evaluation.evaluate import evaluate_model, save_confusion_plot
from ml.training.train_loop import (
    TrainingHistory,
    count_parameters,
    evaluate_loss_accuracy,
    train_model,
    training_wall_time,
)

# --------------------------------------------------------------------------- #
# Synthetic window helper
# --------------------------------------------------------------------------- #

T_WINDOW = 16


def make_sample(label: str = "walking", seed: int = 0) -> WindowSample:
    rng = np.random.default_rng(seed)
    return WindowSample(features=rng.normal(size=(T_WINDOW, INPUT_DIM)).astype(np.float32), label=label)


def make_samples(per_class: int = 3) -> list[WindowSample]:
    return [make_sample(label, seed=i) for label in ACTIVITY_CLASSES for i in range(per_class)]


def tiny_model(model_type: str = "lstm") -> ActivityLSTM:
    return ActivityLSTM(input_dim=INPUT_DIM, hidden_dim=8, num_layers=1, model_type=model_type)


# --------------------------------------------------------------------------- #
# WindowSample / dataset base utilities
# --------------------------------------------------------------------------- #


class TestWindowSample:
    def test_label_index_default_and_custom(self) -> None:
        sample = make_sample("running")
        assert sample.label_index() == ACTIVITY_CLASSES.index("running")
        assert sample.label_index(["lying", "running"]) == 1

    def test_validate_ok(self) -> None:
        make_sample().validate()

    def test_validate_rejects_bad_shape(self) -> None:
        sample = WindowSample(features=np.zeros((4, 3), dtype=np.float32), label="walking")
        with pytest.raises(ValueError, match="must be"):
            sample.validate()

    def test_validate_rejects_unknown_label(self) -> None:
        sample = WindowSample(features=np.zeros((4, INPUT_DIM), dtype=np.float32), label="juggling")
        with pytest.raises(ValueError, match="unknown label"):
            sample.validate()


class TestBatchUtils:
    def test_iter_batches_deterministic_and_covers_all(self) -> None:
        samples = make_samples(2)  # 14 samples
        batches_a = list(iter_batches(samples, batch_size=4, seed=3))
        batches_b = list(iter_batches(samples, batch_size=4, seed=3))
        assert [len(b) for b in batches_a] == [4, 4, 4, 2]
        assert [[s.label_index() for s in b] for b in batches_a] == [
            [s.label_index() for s in b] for b in batches_b
        ]
        flat = [s for batch in batches_a for s in batch]
        assert len(flat) == len(samples)

    def test_iter_batches_no_shuffle_keeps_order(self) -> None:
        samples = make_samples(1)
        batches = list(iter_batches(samples, batch_size=3, shuffle=False))
        assert batches[0] == samples[:3]

    def test_stack_batch(self) -> None:
        batch = make_samples(1)[:3]
        features, labels = stack_batch(batch)
        assert features.shape == (3, T_WINDOW, INPUT_DIM)
        assert features.dtype == np.float32
        assert labels.tolist() == [ACTIVITY_CLASSES.index(s.label) for s in batch]

    def test_split_stratified_deterministic(self) -> None:
        samples = make_samples(per_class=10)  # 70 samples
        train, val, test = train_val_test_split(samples, seed=11)
        assert len(train) + len(val) + len(test) == len(samples)
        again = train_val_test_split(samples, seed=11)
        assert [s.features.tobytes() for s in train] == [s.features.tobytes() for s in again[0]]
        # every class appears in train
        assert {s.label for s in train} == set(ACTIVITY_CLASSES)

    def test_split_without_stratify(self) -> None:
        samples = make_samples(4)
        train, val, test = train_val_test_split(samples, stratify=False, seed=1)
        assert len(train) >= 1 and len(val) >= 1 and len(test) >= 1


class TestActivityDatasetBase:
    def test_summary_counts_per_class(self) -> None:
        class Stub(ActivityDataset):
            name = "stub"

            def load(self) -> list[WindowSample]:
                return make_samples(2)

        summary = Stub().summary()
        assert summary["dataset"] == "stub"
        assert summary["samples"] == len(ACTIVITY_CLASSES) * 2
        assert summary["classes"]["walking"] == 2


# --------------------------------------------------------------------------- #
# NTU skeleton parsing
# --------------------------------------------------------------------------- #


def write_skeleton_file(path, frames: int = 40, joints: int = 25, seed: int = 0) -> None:
    """Emit a minimal NTU-style .skeleton file: frame count, joint count, rows."""
    rng = np.random.default_rng(seed)
    lines = [str(frames)]
    for _ in range(frames):
        values = rng.uniform(0.0, 3.0, size=(joints, 4))
        lines.append(str(joints))
        for row in values:
            lines.append(" ".join(f"{v:.4f}" for v in row))
    path.write_text("\n".join(lines) + "\n")


class TestNtuParsing:
    def test_parse_skeleton_file_shape_and_values(self, tmp_path) -> None:
        path = tmp_path / "S001C001P001R001A001.skeleton"
        write_skeleton_file(path, frames=3)
        parsed = parse_skeleton_file(path)
        assert parsed.shape == (3, 25, 4)
        assert np.isfinite(parsed).all()

    def test_parse_skeleton_file_multi_row_joints(self, tmp_path) -> None:
        """Joints may be split across several text lines."""
        path = tmp_path / "split.skeleton"
        rng = np.random.default_rng(1)
        values = rng.uniform(0, 1, size=(25, 4))
        lines = ["1", "25"]
        flat = [" ".join(f"{v:.4f}" for v in row) for row in values[:10]]
        flat.append(" ".join(f"{v:.4f}" for row in values[10:] for v in row))
        lines.extend(flat)
        path.write_text("\n".join(lines) + "\n")
        parsed = parse_skeleton_file(path)
        assert parsed.shape == (1, 25, 4)

    def test_action_id_from_name(self) -> None:
        assert NtuSkeletonDataset._action_id_from_name("S001C001P001R001A001") == 1
        assert NtuSkeletonDataset._action_id_from_name("S001C001P001R001A017") == 17
        assert NtuSkeletonDataset._action_id_from_name("noaction") is None

    def test_ntu_to_platform_pose_maps_joints(self) -> None:
        rng = np.random.default_rng(2)
        frame_joints = rng.uniform(0.0, 3.0, size=(25, 4))
        scale = _sequence_scale(frame_joints[None, ...])
        pose = ntu_to_platform_pose(frame_joints, scale)
        assert pose.track_id == 0
        assert pose.backend == "ntu-mapped"
        x1, y1, x2, y2 = pose.bbox
        assert x2 > x1 and y2 > y1
        # head joint (NTU 3) must be mapped into the pixel-space frame
        assert pose.keypoints[:, 2].max() > 0.5
        assert (pose.keypoints[:, :2] >= 0).all()

    def test_sequence_scale_clamps_degenerate_span(self) -> None:
        flat = np.zeros((5, 25, 4))
        x_min, y_min, x_span, y_span = _sequence_scale(flat)
        assert x_span > 0 and y_span > 0  # clamped, not zero
        assert x_min == pytest.approx(40.0)
        assert y_min == pytest.approx(FRAME_HEIGHT * 0.2)


class TestNtuSkeletonDataset:
    def test_load_from_skeleton_dir(self, tmp_path) -> None:
        write_skeleton_file(tmp_path / "S001C001P001R001A001.skeleton", frames=40, seed=5)
        dataset = NtuSkeletonDataset(tmp_path, action_map={1: "walking"}, sequence_length=16, stride=8)
        samples = dataset.load()
        assert len(samples) >= 1
        for sample in samples:
            assert sample.label == "walking"
            assert sample.features.shape == (16, INPUT_DIM)
            assert np.isfinite(sample.features).all()

    def test_load_respects_max_samples(self, tmp_path) -> None:
        write_skeleton_file(tmp_path / "S001C001P001R001A002.skeleton", frames=64, seed=6)
        dataset = NtuSkeletonDataset(
            tmp_path, action_map={2: "running"}, sequence_length=16, stride=4, max_samples=3
        )
        assert len(dataset.load()) == 3

    def test_short_sequences_are_skipped(self, tmp_path) -> None:
        write_skeleton_file(tmp_path / "S001C001P001R001A001.skeleton", frames=8, seed=7)
        dataset = NtuSkeletonDataset(tmp_path, action_map={1: "walking"}, sequence_length=16)
        # the sequence loads but is shorter than one window -> no samples
        assert dataset.load() == []

    def test_unmapped_action_is_skipped(self, tmp_path) -> None:
        write_skeleton_file(tmp_path / "S001C001P001R001A099.skeleton", frames=40, seed=8)
        dataset = NtuSkeletonDataset(tmp_path, action_map={1: "walking"}, sequence_length=16)
        with pytest.raises(FileNotFoundError):
            dataset.load()

    def test_npz_source_with_actions(self, tmp_path) -> None:
        rng = np.random.default_rng(9)
        joints = rng.uniform(0, 3, size=(2, 40, 25, 3))
        path = tmp_path / "packed.npz"
        np.savez(path, joints=joints, actions=np.array([1, 2]))
        dataset = NtuSkeletonDataset(
            path, action_map={1: "walking", 2: "running"}, sequence_length=16, stride=16
        )
        samples = dataset.load()
        labels = {s.label for s in samples}
        assert labels == {"walking", "running"}

    def test_npy_source_without_actions_is_skipped(self, tmp_path) -> None:
        rng = np.random.default_rng(10)
        path = tmp_path / "raw.npy"
        np.save(path, rng.uniform(0, 3, size=(1, 40, 25, 3)))
        dataset = NtuSkeletonDataset(path, action_map={1: "walking"}, sequence_length=16)
        with pytest.raises(FileNotFoundError):
            dataset.load()

    def test_missing_directory_raises(self, tmp_path) -> None:
        dataset = NtuSkeletonDataset(tmp_path / "nothing", action_map={1: "walking"})
        with pytest.raises(FileNotFoundError):
            dataset.load()


# --------------------------------------------------------------------------- #
# Activity LSTM checkpointing
# --------------------------------------------------------------------------- #


class TestActivityLSTM:
    def test_predict_proba_sums_to_one(self) -> None:
        model = tiny_model()
        window = make_sample().features
        probabilities = model.predict_proba(window)
        assert probabilities.shape == (len(ACTIVITY_CLASSES),)
        assert probabilities.sum() == pytest.approx(1.0, abs=1e-5)

    def test_gru_variant_forward(self) -> None:
        model = tiny_model(model_type="gru")
        window = make_sample().features
        assert model.predict_proba(window).shape == (len(ACTIVITY_CLASSES),)
        assert model.model_type == "gru"

    def test_save_load_roundtrip(self, tmp_path) -> None:
        model = tiny_model()
        path = tmp_path / "activity.pt"
        saved = model.save(path, training_meta={"val_accuracy": 0.42}, feature_names=FEATURE_NAMES)
        assert saved == path and path.exists()
        loaded, metadata = ActivityLSTM.load(path)
        assert metadata["feature_names"] == FEATURE_NAMES
        assert metadata["training"]["val_accuracy"] == 0.42
        window = make_sample().features
        np.testing.assert_allclose(model.predict_proba(window), loaded.predict_proba(window), atol=1e-6)

    def test_load_missing_checkpoint(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            ActivityLSTM.load(tmp_path / "nope.pt")

    def test_load_rejects_foreign_format(self, tmp_path) -> None:
        import torch

        path = tmp_path / "foreign.pt"
        torch.save({"format": "something-else"}, str(path))
        with pytest.raises(ValueError, match="unrecognized checkpoint format"):
            ActivityLSTM.load(path)

    def test_to_json_summary(self) -> None:
        summary = json.loads(tiny_model().to_json_summary())
        assert summary["model_type"] == "lstm"
        assert summary["input_dim"] == INPUT_DIM
        assert summary["num_classes"] == len(ACTIVITY_CLASSES)


# --------------------------------------------------------------------------- #
# Training loop (tiny model, few epochs, CPU)
# --------------------------------------------------------------------------- #


class TestTrainLoop:
    def test_train_model_improves_history(self) -> None:
        samples = make_samples(per_class=4)
        train, val, _ = train_val_test_split(samples, seed=0)
        model = tiny_model()
        history = train_model(model, train, val, epochs=3, batch_size=8, learning_rate=1e-3, patience=5)
        assert isinstance(history, TrainingHistory)
        assert history.epochs == [1, 2, 3]
        assert len(history.train_loss) == 3
        assert all(0.0 <= acc <= 1.0 for acc in history.val_accuracy)
        assert history.best_epoch() in {1, 2, 3}
        assert history.best_val_accuracy() == max(history.val_accuracy)
        # weights were restored to the best epoch: eval mode active
        model.eval_mode()

    def test_early_stopping_stops_run(self) -> None:
        samples = make_samples(per_class=2)
        train, val, _ = train_val_test_split(samples, seed=1)
        model = tiny_model()
        history = train_model(model, train, val, epochs=20, batch_size=8, patience=1, log_every=5)
        # patience=1: run must stop well before 20 epochs
        assert history.epochs[-1] < 20

    def test_evaluate_loss_accuracy(self) -> None:
        samples = make_samples(2)
        model = tiny_model()
        loss, accuracy = evaluate_loss_accuracy(model, samples, batch_size=8)
        assert loss > 0.0
        assert 0.0 <= accuracy <= 1.0

    def test_count_parameters_and_wall_time(self) -> None:
        model = tiny_model()
        assert count_parameters(model) > 0
        samples = make_samples(1)
        train, val, _ = train_val_test_split(samples, seed=2)
        seconds = training_wall_time(model, train, val, epochs=1, batch_size=8)
        assert seconds > 0.0


# --------------------------------------------------------------------------- #
# Evaluation report
# --------------------------------------------------------------------------- #


class TestEvaluation:
    def test_evaluate_model_report_fields(self) -> None:
        samples = make_samples(2)
        model = tiny_model()
        report = evaluate_model(model, samples)
        assert 0.0 <= report.accuracy <= 1.0
        assert set(report.precision_per_class) == set(ACTIVITY_CLASSES)
        assert set(report.recall_per_class) == set(ACTIVITY_CLASSES)
        assert report.confusion_matrix.shape == (
            len(ACTIVITY_CLASSES),
            len(ACTIVITY_CLASSES),
        )
        assert report.confusion_matrix.sum() == len(samples)
        assert report.inference_ms_mean >= 0.0
        assert report.inference_ms_p95 >= report.inference_ms_mean
        assert sum(report.support_per_class.values()) == len(samples)

    def test_report_text_and_dict(self) -> None:
        report = evaluate_model(tiny_model(), make_samples(1))
        text = report.format_text()
        assert "accuracy:" in text
        assert "confusion matrix" in text
        for label in ACTIVITY_CLASSES:
            assert label[:7] in text
        as_dict = report.to_dict()
        assert as_dict["classes"] == ACTIVITY_CLASSES
        assert as_dict["support"]["walking"] == 1

    def test_confusion_plot_renders_file(self, tmp_path) -> None:
        report = evaluate_model(tiny_model(), make_samples(1))
        path = save_confusion_plot(report, tmp_path / "sub" / "cm.png")
        assert path.exists() and path.stat().st_size > 0


# --------------------------------------------------------------------------- #
# train_activity CLI wiring
# --------------------------------------------------------------------------- #


def cli_args(**overrides) -> argparse.Namespace:
    defaults: dict = {
        "dataset": "synthetic",
        "data": "",
        "action_map": "",
        "samples_per_class": 6,
        "sequence_length": 8,
        "epochs": 1,
        "batch_size": 8,
        "learning_rate": 1e-3,
        "hidden_dim": 8,
        "num_layers": 1,
        "model_type": "lstm",
        "seed": 42,
        "patience": 2,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestTrainActivityCLI:
    def test_build_dataset_synthetic(self) -> None:
        from ml.datasets.synthetic import SyntheticActivityDataset
        from ml.training.train_activity import build_dataset

        dataset = build_dataset(cli_args())
        assert isinstance(dataset, SyntheticActivityDataset)
        samples = dataset.load()
        assert len(samples) == len(ACTIVITY_CLASSES) * 6

    def test_build_dataset_ntu_requires_data(self) -> None:
        from ml.training.train_activity import build_dataset

        with pytest.raises(SystemExit, match="--data"):
            build_dataset(cli_args(dataset="ntu"))

    def test_build_dataset_ntu_requires_action_map(self, tmp_path) -> None:
        from ml.training.train_activity import build_dataset

        with pytest.raises(SystemExit, match="--action-map"):
            build_dataset(cli_args(dataset="ntu", data=str(tmp_path)))

    def test_build_dataset_ntu_reads_json_map(self, tmp_path) -> None:
        from ml.datasets.ntu import NtuSkeletonDataset
        from ml.training.train_activity import build_dataset

        write_skeleton_file(tmp_path / "S001C001P001R001A001.skeleton", frames=40, seed=11)
        map_path = tmp_path / "map.json"
        map_path.write_text(json.dumps({"1": "walking"}))
        dataset = build_dataset(
            cli_args(dataset="ntu", data=str(tmp_path), action_map=str(map_path), sequence_length=16)
        )
        assert isinstance(dataset, NtuSkeletonDataset)
        assert len(dataset.load()) >= 1

    def test_build_dataset_unknown_name(self) -> None:
        from ml.training.train_activity import build_dataset

        with pytest.raises(SystemExit, match="unknown dataset"):
            build_dataset(cli_args(dataset="kth"))

    def test_main_end_to_end_writes_outputs(self, tmp_path, monkeypatch, capsys) -> None:
        import ml.training.train_activity as ta

        checkpoint = tmp_path / "activity_lstm.pt"
        report_dir = tmp_path / "reports"
        monkeypatch.setattr(ta, "CHECKPOINT_PATH", checkpoint)
        monkeypatch.setattr(ta, "REPORT_DIR", report_dir)
        monkeypatch.setattr(
            sys_module(),
            "argv",
            [
                "train_activity",
                "--dataset",
                "synthetic",
                "--samples-per-class",
                "6",
                "--sequence-length",
                "8",
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--hidden-dim",
                "8",
            ],
        )
        ta.main()
        assert checkpoint.exists()
        report = report_dir / "train_report.txt"
        plot = report_dir / "confusion_matrix.png"
        assert report.exists() and "training report" in report.read_text()
        assert plot.exists() and plot.stat().st_size > 0
        out = capsys.readouterr().out
        assert "test-set evaluation" in out
        # checkpoint is loadable and carries the synthetic-domain caveat
        _, metadata = ActivityLSTM.load(checkpoint)
        assert "caveat" in metadata["training"]


def sys_module():
    import sys

    return sys
