"""Train the activity recognition LSTM.

Usage (from the repository root):

    # Synthetic dataset (default — no download required, proves the loop):
    python -m ml.training.train_activity --dataset synthetic

    # NTU RGB+D 120 (requires registered files + verified action map):
    python -m ml.training.train_activity --dataset ntu --data /path/to/skeletons \
        --action-map ml/datasets/ntu_action_map.example.json

Outputs:
    ml/checkpoints/activity_lstm.pt   (checkpoint consumed by the backend)
    ml/evaluation/reports/train_report.txt + confusion_matrix.png

The printed metrics are computed on the held-out validation/test split of
WHATEVER dataset you trained on. For the synthetic dataset they describe the
synthetic domain only — see docs/MODELS.md before quoting any number.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.activity.feature_extractor import FEATURE_NAMES  # noqa: E402
from app.activity.models.lstm_model import ActivityLSTM  # noqa: E402

from ml.datasets.base import train_val_test_split  # noqa: E402
from ml.evaluation.evaluate import evaluate_model, save_confusion_plot  # noqa: E402
from ml.training.train_loop import count_parameters, train_model  # noqa: E402

CHECKPOINT_PATH = REPO_ROOT / "ml/checkpoints/activity_lstm.pt"
REPORT_DIR = REPO_ROOT / "ml/evaluation/reports"


def build_dataset(args: argparse.Namespace):
    if args.dataset == "synthetic":
        from ml.datasets.synthetic import SyntheticActivityDataset

        dataset = SyntheticActivityDataset(
            samples_per_class=args.samples_per_class,
            sequence_length=args.sequence_length,
            seed=args.seed,
        )
    elif args.dataset == "ntu":
        from ml.datasets.ntu import NtuSkeletonDataset

        if not args.data:
            raise SystemExit("--data <path to .skeleton files or .npy> required for ntu")
        if not args.action_map:
            raise SystemExit(
                "--action-map <json mapping NTU action id -> platform label> required;"
                " verify ids against the official list in your dataset copy"
            )
        mapping = json.loads(Path(args.action_map).read_text())
        dataset = NtuSkeletonDataset(  # type: ignore[assignment]  # dynamic ML/ORM boundary
            args.data,
            action_map=mapping,
            sequence_length=args.sequence_length,
        )
    else:
        raise SystemExit(f"unknown dataset {args.dataset!r}")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "ntu"], default="synthetic")
    parser.add_argument("--data", default="", help="NTU data path (ntu dataset only)")
    parser.add_argument("--action-map", default="", help="NTU action id -> label JSON")
    parser.add_argument("--samples-per-class", type=int, default=80)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--model-type", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()

    print(f"== HumanSense AI activity model training ({args.dataset}) ==")
    dataset = build_dataset(args)
    samples = dataset.load()
    print(f"dataset {dataset.name}: {len(samples)} samples")
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    print("class distribution:", json.dumps(counts))

    train, val, test = train_val_test_split(samples, seed=args.seed)
    print(f"split: train={len(train)} val={len(val)} test={len(test)}")

    model = ActivityLSTM(
        input_dim=len(FEATURE_NAMES),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        model_type=args.model_type,
    )
    print(
        f"model: {args.model_type} hidden={args.hidden_dim} layers={args.num_layers}"
        f" params={count_parameters(model)} device=cpu"
    )

    history = train_model(
        model,
        train,
        val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        patience=args.patience,
    )

    report = evaluate_model(model, test)
    print()
    print("== test-set evaluation ==")
    print(report.format_text())

    training_meta = {
        "dataset": dataset.name,
        "dataset_samples": len(samples),
        "train_val_test": [len(train), len(val), len(test)],
        "epochs_run": history.epochs[-1],
        "best_val_accuracy": history.best_val_accuracy(),
        "best_epoch": history.best_epoch(),
        "test_accuracy": report.accuracy,
        "test_f1_macro": float(sum(report.f1_per_class.values()) / len(report.f1_per_class)),
        "inference_ms_mean": report.inference_ms_mean,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "hyperparameters": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
        },
        "caveat": (
            "Metrics describe the training dataset domain only. For the"
            " synthetic dataset they do NOT estimate real-world performance."
        ),
    }

    path = model.save(CHECKPOINT_PATH, training_meta=training_meta, feature_names=FEATURE_NAMES)
    print(f"checkpoint saved: {path}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plot = save_confusion_plot(report, REPORT_DIR / "confusion_matrix.png")
    report_lines = [
        f"training report — {datetime.now(timezone.utc).isoformat()}",
        f"dataset: {dataset.name} ({len(samples)} samples)",
        f"model: {args.model_type} hidden={args.hidden_dim} layers={args.num_layers}",
        "",
        report.format_text(),
        "",
        json.dumps(training_meta, indent=2, default=str),
    ]
    report_path = REPORT_DIR / "train_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"report saved: {report_path}")
    print(f"confusion matrix plot: {plot}")


if __name__ == "__main__":
    main()
