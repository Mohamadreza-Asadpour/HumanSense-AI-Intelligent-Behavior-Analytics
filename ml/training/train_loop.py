"""Training loop utilities for the activity LSTM."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from app.activity.models.lstm_model import ActivityLSTM

from ml.datasets.base import WindowSample, stack_batch


@dataclass
class TrainingHistory:
    epochs: list[int]
    train_loss: list[float]
    val_loss: list[float]
    val_accuracy: list[float]

    def best_epoch(self) -> int:
        """Epoch number (1-based) with the highest validation accuracy."""
        if not self.epochs:
            return 0
        return int(self.epochs[int(np.argmax(self.val_accuracy))])

    def best_val_accuracy(self) -> float:
        return float(np.max(self.val_accuracy))


def train_model(
    model: ActivityLSTM,
    train_samples: Sequence[WindowSample],
    val_samples: Sequence[WindowSample],
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 42,
    patience: int = 5,
    log_every: int = 1,
) -> TrainingHistory:
    """Train with early stopping on validation accuracy (CPU-friendly)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = TrainingHistory(epochs=[], train_loss=[], val_loss=[], val_accuracy=[])
    best_val_accuracy = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train_mode()
        losses: list[float] = []
        for batch in _batched(train_samples, batch_size, seed + epoch):  # type: ignore[WindowSample]  # dynamic ML/ORM boundary
            features, labels = stack_batch(batch)
            features_t = torch.from_numpy(features)
            labels_t = torch.from_numpy(labels)
            optimizer.zero_grad()
            logits = model.forward(features_t)
            loss = criterion(logits, labels_t)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))

        val_loss, val_accuracy = evaluate_loss_accuracy(model, val_samples, batch_size)
        history.epochs.append(epoch)
        history.train_loss.append(float(np.mean(losses)) if losses else 0.0)
        history.val_loss.append(val_loss)
        history.val_accuracy.append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            epochs_without_improvement = 0
            best_state = {
                "rnn": {k: v.detach().clone() for k, v in model.rnn.state_dict().items()},
                "head": {k: v.detach().clone() for k, v in model.head.state_dict().items()},
            }
        else:
            epochs_without_improvement += 1

        if (epoch - 1) % log_every == 0 or epoch == epochs:
            print(
                f"epoch {epoch:3d} | train_loss {history.train_loss[-1]:.4f}"
                f" | val_loss {val_loss:.4f} | val_acc {val_accuracy:.3f}",
                flush=True,
            )
        if epochs_without_improvement >= patience:
            print(f"early stopping at epoch {epoch} (no val improvement in {patience})")
            break

    if best_state is not None:
        model.rnn.load_state_dict(best_state["rnn"])
        model.head.load_state_dict(best_state["head"])
        model.eval_mode()
    return history


def evaluate_loss_accuracy(
    model: ActivityLSTM, samples: Sequence[WindowSample], batch_size: int
) -> tuple[float, float]:
    import torch
    import torch.nn as nn

    criterion = nn.CrossEntropyLoss()
    model.eval_mode()
    losses: list[float] = []
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in _batched(list(samples), batch_size, seed=0, shuffle=False):
            features, labels = stack_batch(batch)
            logits = model.forward(torch.from_numpy(features))
            losses.append(float(criterion(logits, torch.from_numpy(labels))))
            predictions = logits.argmax(dim=-1).numpy()
            correct += int((predictions == labels).sum())
            total += len(labels)
    return float(np.mean(losses)) if losses else 0.0, correct / max(total, 1)


def _batched(samples: Sequence[WindowSample], batch_size: int, seed: int, shuffle: bool = True):
    from ml.datasets.base import iter_batches

    yield from iter_batches(samples, batch_size, shuffle=shuffle, seed=seed)  # type: ignore[arg-type]


def count_parameters(model: ActivityLSTM) -> int:
    return sum(p.numel() for p in model.parameters())


def training_wall_time(
    model: ActivityLSTM,
    train_samples: Sequence[WindowSample],
    val_samples: Sequence[WindowSample],
    epochs: int = 1,
    batch_size: int = 32,
) -> float:
    """Seconds per epoch estimate (one timed epoch)."""
    start = time.perf_counter()
    train_model(
        model,
        train_samples[:512],
        val_samples[:128],
        epochs=1,
        batch_size=batch_size,
    )
    return time.perf_counter() - start
