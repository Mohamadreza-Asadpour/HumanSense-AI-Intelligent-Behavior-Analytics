"""Activity classification interface: rule-based baseline + LSTM model.

Two implementations share one interface and one feature contract:

* :class:`RuleBasedActivityClassifier` — deterministic, interpretable
  heuristics over window aggregates. Always available, no training required.
  This is a *heuristic baseline*, not a learned model; predictions carry
  ``source="rule-based"``.
* :class:`LSTMActivityClassifier` — the trained recurrent model from
  ``app.activity.models.lstm_model``. Active only when a valid checkpoint
  exists; predictions carry ``source="lstm"``.

Every prediction below ``unknown_threshold`` confidence is reported as
``unknown`` — the system never pretends certainty it does not have.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.activity.feature_extractor import window_summary
from app.activity.models.lstm_model import ACTIVITY_CLASSES, ActivityLSTM
from app.core.config import ActivityConfig
from app.core.logging import get_logger

logger = get_logger("activity")

UNKNOWN_LABEL = "unknown"


@dataclass
class ActivityPrediction:
    label: str
    confidence: float
    source: str  # "rule-based" | "lstm"
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "probabilities": {k: round(v, 3) for k, v in self.probabilities.items()},
        }


class BaseActivityClassifier(ABC):
    """Interface implemented by all activity classifiers."""

    source: str = "base"

    @abstractmethod
    def classify(self, window: np.ndarray) -> ActivityPrediction:
        """Classify one (T, F) feature window."""

    @abstractmethod
    def is_available(self) -> bool: ...

    def info(self) -> dict:
        return {"source": self.source, "available": self.is_available()}


class RuleBasedActivityClassifier(BaseActivityClassifier):
    """Deterministic heuristic baseline.

    Decision logic (evaluated in priority order) over window aggregates:

    1. ``falling``  — strong downward hip velocity + head below hips signal
    2. ``lying``    — horizontal body (aspect ratio / torso angle)
    3. ``sitting``  — bent knees + lowered hip + little horizontal motion
    4. ``bending``  — torso angle elevated without knee bend or lying signals
    5. ``running``  — horizontal speed above the running threshold
    6. ``walking``  — horizontal speed above the walking threshold
    7. ``standing`` — everything else with acceptable confidence
    """

    source = "rule-based"

    # Speed thresholds in frame-widths per SECOND (fps-independent heuristics;
    # walking ~1.4 m/s and running ~3.5 m/s map into these ranges for typical
    # fixed-camera views — document deviations for your camera geometry).
    WALK_SPEED = 0.08
    RUN_SPEED = 0.55
    SIT_HIP_HEIGHT = 0.62  # hip center below 62% of frame height
    BEND_ANGLE = 25.0
    LIE_ANGLE = 50.0
    # Fall dynamics threshold (frame-heights per second, downward).
    FALL_DROP_SPEED = -0.35

    def classify(self, window: np.ndarray) -> ActivityPrediction:
        s = window_summary(window)
        speed = s["speed_mean"]
        torso = s["torso_angle_deg"]
        confidence = min(s["pose_confidence"] * 1.4, 0.99)

        # 1. falling: clear downward dynamics within the window
        if s["hip_vy_min"] < self.FALL_DROP_SPEED and s["head_below_hips"] > 0.25:
            return ActivityPrediction("falling", max(confidence, 0.55), self.source)

        # 2. lying: predominantly horizontal body
        if s["aspect_ratio"] > 1.0 or torso > self.LIE_ANGLE:
            conf = confidence if s["aspect_ratio"] > 1.2 or torso > self.LIE_ANGLE else confidence * 0.75
            return ActivityPrediction("lying", conf, self.source)

        # 3. sitting: bent knees, low hip, slow
        if s["knees_bent"] > 0.5 and s["hip_cy_mean"] > self.SIT_HIP_HEIGHT and speed < self.WALK_SPEED * 2:
            return ActivityPrediction("sitting", confidence * 0.9, self.source)

        # 4. bending: torso tilted, still vertical-ish, knees not strongly bent
        if torso > self.BEND_ANGLE and s["knees_bent"] < 0.5 and speed < self.RUN_SPEED:
            return ActivityPrediction("bending", confidence * 0.7, self.source)

        # 5/6. locomotion
        if speed > self.RUN_SPEED:
            return ActivityPrediction("running", confidence, self.source)
        if speed > self.WALK_SPEED:
            return ActivityPrediction("walking", confidence, self.source)

        # 7. standing / uncertain
        if confidence < 0.3:
            return ActivityPrediction(UNKNOWN_LABEL, confidence, self.source)
        return ActivityPrediction("standing", confidence, self.source)

    def is_available(self) -> bool:
        return True


class LSTMActivityClassifier(BaseActivityClassifier):
    """Trained recurrent model; requires a valid checkpoint file."""

    source = "lstm"

    def __init__(self, checkpoint_path: str | Path, unknown_threshold: float = 0.5) -> None:
        self._checkpoint = Path(checkpoint_path)
        self._unknown_threshold = unknown_threshold
        self._model: ActivityLSTM | None = None
        self._classes: list[str] = ACTIVITY_CLASSES

    def is_available(self) -> bool:
        return self._checkpoint.exists()

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.is_available():
            raise FileNotFoundError(
                f"LSTM checkpoint not found at {self._checkpoint}. Train one with:"
                " python -m ml.training.train_activity --config config/default.yaml"
            )
        self._model, metadata = ActivityLSTM.load(self._checkpoint)
        self._classes = metadata.get("classes", ACTIVITY_CLASSES)
        logger.info(
            "Loaded activity LSTM from %s (val_accuracy=%s)",
            self._checkpoint,
            metadata.get("training", {}).get("val_accuracy"),
        )

    def classify(self, window: np.ndarray) -> ActivityPrediction:
        if self._model is None:
            self.load()
        probabilities = self._model.predict_proba(window)  # type: ignore[union-attr]
        best = int(np.argmax(probabilities))
        confidence = float(probabilities[best])
        label = self._classes[best] if best < len(self._classes) else UNKNOWN_LABEL
        probs = {
            name: float(probabilities[i]) for i, name in enumerate(self._classes) if i < len(probabilities)
        }
        if confidence < self._unknown_threshold:
            return ActivityPrediction(UNKNOWN_LABEL, confidence, self.source, probs)
        return ActivityPrediction(label, confidence, self.source, probs)


def create_activity_classifier(config: ActivityConfig) -> BaseActivityClassifier:
    """Factory honoring configuration; degrades honestly to rule-based."""
    if config.classifier == "lstm":
        lstm = LSTMActivityClassifier(config.lstm_checkpoint, config.unknown_threshold)
        if lstm.is_available():
            try:
                lstm.load()
                return lstm
            except Exception as exc:
                logger.warning("LSTM checkpoint unusable (%s); using rule-based", exc)
        else:
            logger.warning(
                "activity.classifier=lstm but no checkpoint at %s;"
                " using rule-based baseline until a model is trained"
                " (python -m ml.training.train_activity)",
                config.lstm_checkpoint,
            )
    return RuleBasedActivityClassifier()
