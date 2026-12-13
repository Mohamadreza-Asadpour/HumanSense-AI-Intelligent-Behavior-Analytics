"""Fall detection: temporal, evidence-based state machine per tracked person.

States:
    NORMAL -> POSSIBLE_FALL -> FALL_CONFIRMED -> COOLDOWN -> NORMAL

Design principles (see docs/MODELS.md, "Fall detection"):

* A horizontal posture alone is NEVER a confirmed fall. Confirmation
  requires *temporal evidence of fall dynamics* — a rapid vertical drop of
  the hip/body center within the recent window — sustained over
  ``confirm_window`` frames.
* A person who is horizontal from the moment they first appear (e.g. lying
  down, exercising, sleeping) stays in POSSIBLE_FALL with reason
  ``static_lying``: the system reports suspicion without asserting an
  accident it cannot verify.
* After confirmation the person enters a cooldown; recovery (upright
  posture held for ``recovery_frames``) returns them to NORMAL.

Confidence is a weighted combination of neutral kinematic signals; it is a
screening score, not proof of an emergency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from app.core.config import FallConfig
from app.core.logging import get_logger
from app.pose.geometry import bbox_aspect_ratio, bbox_iou, torso_angle_from_vertical
from app.pose.landmarks import PersonPose
from app.tracking.track_manager import TrackedPerson

logger = get_logger("behavior")


class FallState(str, Enum):
    NORMAL = "normal"
    POSSIBLE_FALL = "possible_fall"
    FALL_CONFIRMED = "fall_confirmed"
    COOLDOWN = "cooldown"


EVENT_SUSPECTED = "fall_suspected"
EVENT_CONFIRMED = "fall_confirmed"


@dataclass
class FallAssessment:
    """Outcome of one frame's evaluation for one track."""

    track_id: int
    state: FallState
    suspicion_score: float
    signals: dict[str, float] = field(default_factory=dict)
    event_type: str | None = None  # EVENT_SUSPECTED / EVENT_CONFIRMED / None
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "state": self.state.value,
            "suspicion_score": round(self.suspicion_score, 3),
            "signals": {k: round(v, 3) for k, v in self.signals.items()},
            "event_type": self.event_type,
            "reason": self.reason,
        }


class FallDetector:
    """Temporal fall state machine; one instance per camera stream."""

    def __init__(self, config: FallConfig) -> None:
        self._cfg = config
        self._states: dict[int, FallState] = {}
        self._suspicious_frames: dict[int, int] = {}
        self._recovery_frames: dict[int, int] = {}
        self._cooldown_until: dict[int, float] = {}
        self._last_event_ts: dict[int, float] = {}
        self._reasons: dict[int, str] = {}
        # Latched per-episode evidence: fall dynamics observed since the
        # suspicious episode began (the drop happens at the START of a fall,
        # confirmation persists over the following frames of stillness).
        self._episode_dynamics: dict[int, bool] = {}
        # Recent hip (or body-center) heights per track, normalized by frame
        # height: the primary kinematic evidence channel.
        self._hip_history: dict[int, list[tuple[int, float]]] = {}
        self._hip_history_limit = 30
        # Episode records enabling evidence transfer across tracker id
        # switches (occlusions or fast shape changes can re-id a person
        # mid-fall; the episode belongs to the *person*, not the id).
        self._episode_records: dict[int, dict] = {}

    def _transfer_episode_if_needed(self, track: TrackedPerson, frame_id: int) -> None:
        """Adopt a recent episode from an overlapping vanished track id."""
        if track.track_id in self._states:
            return
        for donor_id, record in list(self._episode_records.items()):
            if donor_id == track.track_id:
                continue
            if frame_id - record["frame_id"] > 10:
                continue
            iou = bbox_iou(track.bbox, record["bbox"])
            if iou < 0.20:
                continue
            self._states[track.track_id] = FallState.POSSIBLE_FALL
            self._suspicious_frames[track.track_id] = record["suspicious"]
            self._episode_dynamics[track.track_id] = record["dynamics"]
            self._hip_history[track.track_id] = list(self._hip_history.get(donor_id, []))
            logger.debug(
                "Transferred fall episode from track %d to %d (iou=%.2f)",
                donor_id,
                track.track_id,
                iou,
            )
            self._episode_records.pop(donor_id, None)
            break

    # ------------------------------------------------------------------ #
    def update(
        self,
        track: TrackedPerson,
        pose: PersonPose | None,
        frame_id: int,
        timestamp: float,
        frame_height: int,
    ) -> FallAssessment:
        track_id = track.track_id
        self._transfer_episode_if_needed(track, frame_id)
        state = self._states.get(track_id, FallState.NORMAL)

        signals = self._compute_signals(track, pose, frame_height, frame_id, timestamp)
        score = self._score(signals)

        if state is FallState.NORMAL:
            state, event = self._step_normal(track_id, score, signals, timestamp)
        elif state is FallState.POSSIBLE_FALL:
            state, event = self._step_possible(track_id, score, signals, timestamp)
        elif state is FallState.FALL_CONFIRMED:
            self._states[track_id] = FallState.COOLDOWN
            self._cooldown_until[track_id] = timestamp + self._cfg.cooldown_seconds
            self._recovery_frames[track_id] = 0
            event = None
            state = FallState.COOLDOWN
        else:  # COOLDOWN
            state, event = self._step_cooldown(track_id, signals, score, timestamp)

        # Persist the (possibly unchanged) state so introspection and the
        # summary reflect every actively tracked person.
        self._states[track_id] = state

        # Maintain episode records (for id-switch transfer); resolved states
        # drop the record.
        if state is FallState.POSSIBLE_FALL:
            self._episode_records[track_id] = {
                "bbox": track.bbox,
                "suspicious": self._suspicious_frames.get(track_id, 0),
                "dynamics": self._episode_dynamics.get(track_id, False),
                "frame_id": frame_id,
            }
        else:
            self._episode_records.pop(track_id, None)

        return FallAssessment(
            track_id=track_id,
            state=state,
            suspicion_score=score,
            signals=signals,
            event_type=event,
            reason=self._reasons.get(track_id, ""),
        )

    # ------------------------------------------------------------------ #
    # Signal computation
    # ------------------------------------------------------------------ #
    def _compute_signals(
        self,
        track: TrackedPerson,
        pose: PersonPose | None,
        frame_height: int,
        frame_id: int,
        timestamp: float,
    ) -> dict[str, float]:
        fh = max(frame_height, 1)
        signals: dict[str, float] = {}

        aspect = bbox_aspect_ratio(track.bbox)
        signals["horizontal_bbox"] = float(aspect >= self._cfg.aspect_ratio_threshold)

        torso_angle = None
        if pose is not None:
            shoulder = pose.shoulder_center
            hip = pose.hip_center
            if shoulder and hip:
                torso_angle = torso_angle_from_vertical(shoulder, hip)
        signals["horizontal_torso"] = float(
            torso_angle is not None and torso_angle >= self._cfg.lying_torso_angle_deg
        )
        signals["torso_angle_norm"] = min(torso_angle / 90.0, 1.0) if torso_angle is not None else 0.0

        # Body-height dynamics: prefer the pose hip center; fall back to the
        # bbox center (hip landmarks may be occluded when lying). Speeds are
        # per SECOND (fps-independent).
        hip = pose.hip_center if pose is not None else None
        body_y = (hip[1] / fh) if hip else ((track.bbox[1] + track.bbox[3]) / 2.0) / fh
        history = self._hip_history.setdefault(track.track_id, [])
        history.append((timestamp, body_y))  # type: ignore[arg-type]  # dynamic ML/ORM boundary
        if len(history) > self._hip_history_limit:
            del history[: len(history) - self._hip_history_limit]

        recent = history[-self._cfg.confirm_window :]
        max_drop_speed = 0.0
        window_drop = 0.0
        if len(recent) >= 2:
            speeds = [(yb - ya) / max(tb - ta, 1e-3) for (ta, ya), (tb, yb) in zip(recent[:-1], recent[1:])]
            max_drop_speed = max(speeds)
            window_drop = recent[-1][1] - recent[0][1]
        signals["drop_speed"] = max(0.0, max_drop_speed)
        signals["hip_dropped"] = max(0.0, window_drop)
        has_dynamics = (
            max_drop_speed >= self._cfg.vertical_speed_threshold or window_drop >= self._cfg.hip_drop_ratio
        )
        signals["fall_dynamics"] = float(has_dynamics)
        return signals

    def _score(self, signals: dict[str, float]) -> float:
        score = (
            0.30 * signals["horizontal_bbox"]
            + 0.25 * signals["horizontal_torso"]
            + 0.35 * signals["fall_dynamics"]
            + 0.10 * signals["torso_angle_norm"]
        )
        return float(np.clip(score, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # State transitions
    # ------------------------------------------------------------------ #
    def _step_normal(
        self, track_id: int, score: float, signals: dict[str, float], timestamp: float
    ) -> tuple[FallState, str | None]:
        if score >= 0.45:
            self._states[track_id] = FallState.POSSIBLE_FALL
            self._suspicious_frames[track_id] = 1
            self._episode_dynamics[track_id] = signals.get("fall_dynamics", 0.0) >= 1.0
            self._last_event_ts[track_id] = timestamp
            return FallState.POSSIBLE_FALL, EVENT_SUSPECTED
        return FallState.NORMAL, None

    def _step_possible(
        self,
        track_id: int,
        score: float,
        signals: dict[str, float],
        timestamp: float,
    ) -> tuple[FallState, str | None]:
        if score >= 0.45:
            self._suspicious_frames[track_id] = self._suspicious_frames.get(track_id, 0) + 1
            if signals.get("fall_dynamics", 0.0) >= 1.0:
                self._episode_dynamics[track_id] = True
        suspicious = self._suspicious_frames.get(track_id, 0)

        # Confirmation requires temporal persistence AND fall dynamics
        # observed at some point during this episode: static lying (no
        # dynamics) is reported as suspected only.
        if suspicious >= self._cfg.confirm_window and self._episode_dynamics.get(track_id, False):
            self._states[track_id] = FallState.FALL_CONFIRMED
            self._reasons[track_id] = "fall_dynamics_confirmed"
            logger.info(
                "Fall CONFIRMED for track %d (temporal persistence + dynamics)",
                track_id,
            )
            return FallState.FALL_CONFIRMED, EVENT_CONFIRMED

        if suspicious >= self._cfg.confirm_window and not self._episode_dynamics.get(track_id, False):
            self._reasons[track_id] = "static_lying"
            # Remain suspicious without asserting an accident.
            return FallState.POSSIBLE_FALL, None

        # Recovery: clearly upright again.
        if score < 0.2:
            self._recovery_frames[track_id] = self._recovery_frames.get(track_id, 0) + 1
            if self._recovery_frames.get(track_id, 0) >= 6:
                self._reset_track(track_id)
                return FallState.NORMAL, None
        else:
            self._recovery_frames[track_id] = 0
        return FallState.POSSIBLE_FALL, None

    def _step_cooldown(
        self,
        track_id: int,
        signals: dict[str, float],
        score: float,
        timestamp: float,
    ) -> tuple[FallState, str | None]:
        cooldown_done = timestamp >= self._cooldown_until.get(track_id, 0.0)
        upright = signals["horizontal_bbox"] == 0.0 and signals["horizontal_torso"] == 0.0
        if upright:
            self._recovery_frames[track_id] = self._recovery_frames.get(track_id, 0) + 1
        else:
            self._recovery_frames[track_id] = 0
        recovered = self._recovery_frames.get(track_id, 0) >= 10
        if cooldown_done and recovered:
            self._reset_track(track_id)
            logger.info("Track %d recovered after fall cooldown", track_id)
            return FallState.NORMAL, None
        return FallState.COOLDOWN, None

    def _reset_track(self, track_id: int) -> None:
        self._states[track_id] = FallState.NORMAL
        self._suspicious_frames[track_id] = 0
        self._recovery_frames[track_id] = 0
        self._reasons[track_id] = ""
        self._episode_dynamics[track_id] = False

    def forget(self, track_id: int) -> None:
        self._states.pop(track_id, None)
        self._suspicious_frames.pop(track_id, None)
        self._recovery_frames.pop(track_id, None)
        self._cooldown_until.pop(track_id, None)
        self._last_event_ts.pop(track_id, None)
        self._reasons.pop(track_id, None)
        self._episode_dynamics.pop(track_id, None)
        self._hip_history.pop(track_id, None)
        self._episode_records.pop(track_id, None)

    def state_of(self, track_id: int) -> FallState:
        return self._states.get(track_id, FallState.NORMAL)

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for state in self._states.values():
            counts[state.value] = counts.get(state.value, 0) + 1
        return {"tracked_people_states": counts}
