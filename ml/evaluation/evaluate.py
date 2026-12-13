"""Model evaluation: classification metrics and confusion matrix.

Metrics are computed with scikit-learn on the exact samples passed in and
reported verbatim — no rounding up, no silent class merging.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from app.activity.models.lstm_model import ACTIVITY_CLASSES, ActivityLSTM

from ml.datasets.base import WindowSample, stack_batch


@dataclass
class EvaluationReport:
    accuracy: float
    precision_per_class: dict[str, float]
    recall_per_class: dict[str, float]
    f1_per_class: dict[str, float]
    confusion_matrix: np.ndarray  # (C, C), rows=true, cols=predicted
    classes: list[str]
    support_per_class: dict[str, int]
    inference_ms_mean: float
    inference_ms_p95: float

    def to_dict(self) -> dict:
        return {
            "accuracy": round(self.accuracy, 4),
            "precision": {k: round(v, 3) for k, v in self.precision_per_class.items()},
            "recall": {k: round(v, 3) for k, v in self.recall_per_class.items()},
            "f1": {k: round(v, 3) for k, v in self.f1_per_class.items()},
            "support": self.support_per_class,
            "inference_ms_mean": round(self.inference_ms_mean, 2),
            "inference_ms_p95": round(self.inference_ms_p95, 2),
            "classes": self.classes,
        }

    def format_text(self) -> str:
        lines = [
            f"accuracy: {self.accuracy:.4f}",
            f"inference latency: mean {self.inference_ms_mean:.2f} ms / p95 {self.inference_ms_p95:.2f} ms",
            "",
            f"{'class':<12} {'precision':>9} {'recall':>9} {'f1':>9} {'support':>8}",
        ]
        for label in self.classes:
            lines.append(
                f"{label:<12} {self.precision_per_class.get(label, 0.0):>9.3f}"
                f" {self.recall_per_class.get(label, 0.0):>9.3f}"
                f" {self.f1_per_class.get(label, 0.0):>9.3f}"
                f" {self.support_per_class.get(label, 0):>8d}"
            )
        lines.append("")
        lines.append("confusion matrix (rows=true, cols=predicted; classes order as above)")
        header = "        " + " ".join(f"{c[:7]:>7}" for c in self.classes)
        lines.append(header)
        for i, label in enumerate(self.classes):
            row = " ".join(f"{int(v):>7d}" for v in self.confusion_matrix[i])
            lines.append(f"{label[:7]:>7}  {row}")
        return "\n".join(lines)


def evaluate_model(
    model: ActivityLSTM,
    samples: Sequence[WindowSample],
    classes: list[str] | None = None,
) -> EvaluationReport:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    classes = classes or ACTIVITY_CLASSES
    features, labels = stack_batch(list(samples))
    predictions: list[int] = []
    latencies: list[float] = []
    import time

    for i in range(features.shape[0]):
        start = time.perf_counter()
        probabilities = model.predict_proba(features[i])
        latencies.append((time.perf_counter() - start) * 1000.0)
        predictions.append(int(np.argmax(probabilities)))
    predictions_arr = np.array(predictions)

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions_arr, labels=list(range(len(classes))), zero_division=0
    )
    cm = confusion_matrix(labels, predictions_arr, labels=list(range(len(classes))))
    return EvaluationReport(
        accuracy=float((predictions_arr == labels).mean()),
        precision_per_class={classes[i]: float(precision[i]) for i in range(len(classes))},
        recall_per_class={classes[i]: float(recall[i]) for i in range(len(classes))},
        f1_per_class={classes[i]: float(f1[i]) for i in range(len(classes))},
        confusion_matrix=cm,
        classes=classes,
        support_per_class={classes[i]: int(support[i]) for i in range(len(classes))},
        inference_ms_mean=float(np.mean(latencies)),
        inference_ms_p95=float(np.percentile(latencies, 95)),
    )


def save_confusion_plot(report: EvaluationReport, path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm

    for font in (
        "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            fm.fontManager.addfont(font)
        except Exception:
            pass
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = ax.imshow(report.confusion_matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(report.classes)), report.classes, rotation=45, ha="right")
    ax.set_yticks(range(len(report.classes)), report.classes)
    threshold = report.confusion_matrix.max() / 2.0
    for i in range(len(report.classes)):
        for j in range(len(report.classes)):
            value = report.confusion_matrix[i, j]
            ax.text(
                j,
                i,
                str(int(value)),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=9,
            )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix (accuracy {report.accuracy:.3f})")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
