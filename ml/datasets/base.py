"""Dataset interfaces for activity recognition.

A *sample* is a fixed-length window of per-frame pose feature vectors plus a
class label. Every dataset implementation must produce samples whose feature
layout matches :data:`app.activity.feature_extractor.FEATURE_NAMES` — this is
the same contract the runtime pipeline uses, so a model trained on any
dataset here is directly usable by the live system.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from app.activity.feature_extractor import INPUT_DIM
from app.activity.models.lstm_model import ACTIVITY_CLASSES


@dataclass(slots=True)
class WindowSample:
    """One (T, F) feature window with a label."""

    features: np.ndarray  # (T, INPUT_DIM) float32
    label: str

    def label_index(self, classes: list[str] | None = None) -> int:
        classes = classes or ACTIVITY_CLASSES
        return classes.index(self.label)

    def validate(self) -> None:
        if self.features.ndim != 2 or self.features.shape[1] != INPUT_DIM:
            raise ValueError(f"sample features must be (T, {INPUT_DIM}), got {self.features.shape}")
        if self.label not in ACTIVITY_CLASSES:
            raise ValueError(f"unknown label {self.label!r}; expected {ACTIVITY_CLASSES}")


class ActivityDataset(ABC):
    """Interface for labeled window datasets."""

    name: str = "base"

    @abstractmethod
    def load(self) -> list[WindowSample]:
        """Load all samples (small datasets fit in memory by design)."""

    def summary(self) -> dict:
        samples = self.load()
        counts: dict[str, int] = {}
        for sample in samples:
            counts[sample.label] = counts.get(sample.label, 0) + 1
        return {
            "dataset": self.name,
            "samples": len(samples),
            "classes": counts,
        }


def iter_batches(
    samples: list[WindowSample],
    batch_size: int,
    shuffle: bool = True,
    seed: int = 0,
) -> Iterator[list[WindowSample]]:
    """Yield batches of samples (optionally shuffled deterministically)."""
    indices = np.arange(len(samples))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
    for start in range(0, len(samples), batch_size):
        batch = [samples[i] for i in indices[start : start + batch_size]]
        if batch:
            yield batch


def stack_batch(batch: list[WindowSample]) -> tuple[np.ndarray, np.ndarray]:
    """Stack a batch into (B, T, F) features and (B,) label indices."""
    features = np.stack([s.features for s in batch]).astype(np.float32)
    labels = np.array([s.label_index() for s in batch], dtype=np.int64)
    return features, labels


def train_val_test_split(
    samples: list[WindowSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    stratify: bool = True,
) -> tuple[list[WindowSample], list[WindowSample], list[WindowSample]]:
    """Deterministic (optionally stratified) split."""
    rng = np.random.default_rng(seed)
    train: list[WindowSample] = []
    val: list[WindowSample] = []
    test: list[WindowSample] = []

    if stratify:
        groups: dict[str, list[WindowSample]] = {}
        for sample in samples:
            groups.setdefault(sample.label, []).append(sample)
        strata = list(groups.values())
    else:
        strata = [samples]

    for group in strata:
        group = list(group)
        order = rng.permutation(len(group))
        n = len(group)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        for i, idx in enumerate(order):
            sample = group[idx]
            if i < n_train:
                train.append(sample)
            elif i < n_train + n_val:
                val.append(sample)
            else:
                test.append(sample)
    return train, val, test
