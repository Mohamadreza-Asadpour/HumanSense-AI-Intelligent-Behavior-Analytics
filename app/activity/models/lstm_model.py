"""Activity recognition models: the PyTorch LSTM/GRU classifier.

Architecture: stacked recurrent encoder (LSTM by default, GRU optional) over
per-frame pose feature vectors, followed by a small MLP head. Input is a
(T, F) window of features from :mod:`app.activity.feature_extractor`; output
is logits over :data:`ACTIVITY_CLASSES`.

Checkpoints store model hyperparameters alongside the weights so inference
can always rebuild the exact architecture:

    {
        "format": "humansense-activity-lstm",
        "version": 1,
        "classes": [...],
        "feature_names": [...],
        "config": {"input_dim": ..., "hidden_dim": ..., "num_layers": ...,
                   "model_type": "lstm" | "gru"},
        "training": {"epochs": ..., "val_accuracy": ..., ...},
        "state_dict": {...},
    }

The checkpoint in ``ml/checkpoints/activity_lstm.pt`` is NOT shipped with the
repository. Train one with ``python -m ml.training.train_activity`` (see
docs/MODELS.md). Without a checkpoint the platform uses the rule-based
baseline and reports ``classifier: rule-based`` in every response — the two
are never conflated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ACTIVITY_CLASSES: list[str] = [
    "standing",
    "walking",
    "running",
    "sitting",
    "lying",
    "bending",
    "falling",
]

CHECKPOINT_FORMAT = "humansense-activity-lstm"
CHECKPOINT_VERSION = 1


class ActivityLSTM:
    """Recurrent activity classifier (torch.nn LSTM/GRU + MLP head).

    Wraps a torch module so the rest of the codebase never touches torch
    internals directly; also handles checkpoint save/load and softmax
    prediction.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        num_classes: int = len(ACTIVITY_CLASSES),
        model_type: str = "lstm",
        dropout: float = 0.1,
    ) -> None:
        import torch
        import torch.nn as nn

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.model_type = model_type
        self._torch = torch
        rnn_cls = nn.LSTM if model_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: Any) -> Any:
        """x: (B, T, F) float tensor -> logits (B, num_classes)."""
        torch = self._torch
        output, _ = self.rnn(x)
        last = output[:, -1, :]  # final timestep
        return self.head(last)

    def predict_proba(self, window: np.ndarray) -> np.ndarray:
        """Softmax probabilities for one (T, F) window."""
        torch = self._torch
        tensor = torch.from_numpy(window.astype(np.float32)).unsqueeze(0)
        self.eval_mode()
        with torch.no_grad():
            logits = self.forward(tensor)
            return torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    def eval_mode(self) -> None:
        self.rnn.eval()
        self.head.eval()

    def train_mode(self) -> None:
        self.rnn.train()
        self.head.train()

    def parameters(self):  # pragma: no cover - passthrough
        return list(self.rnn.parameters()) + list(self.head.parameters())

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    def save(
        self,
        path: str | Path,
        training_meta: dict[str, Any] | None = None,
        feature_names: list[str] | None = None,
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch = self._torch
        payload = {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "classes": ACTIVITY_CLASSES,
            "feature_names": feature_names or [],
            "config": {
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "num_classes": self.num_classes,
                "model_type": self.model_type,
            },
            "training": training_meta or {},
            "state_dict": {
                "rnn": {k: v.detach().cpu() for k, v in self.rnn.state_dict().items()},
                "head": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
            },
        }
        torch.save(payload, str(path))
        return path

    @classmethod
    def load(cls, path: str | Path) -> tuple[ActivityLSTM, dict[str, Any]]:
        """Load a checkpoint; returns (model, metadata)."""
        import torch

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"unrecognized checkpoint format in {path}")
        config = payload["config"]
        model = cls(
            input_dim=config["input_dim"],
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            num_classes=config.get("num_classes", len(payload.get("classes", ACTIVITY_CLASSES))),
            model_type=config.get("model_type", "lstm"),
        )
        model.rnn.load_state_dict(payload["state_dict"]["rnn"])
        model.head.load_state_dict(payload["state_dict"]["head"])
        model.eval_mode()
        metadata = {
            "classes": payload.get("classes", ACTIVITY_CLASSES),
            "feature_names": payload.get("feature_names", []),
            "training": payload.get("training", {}),
        }
        return model, metadata

    def to_json_summary(self) -> str:
        return json.dumps(
            {
                "model_type": self.model_type,
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "num_classes": self.num_classes,
            }
        )
