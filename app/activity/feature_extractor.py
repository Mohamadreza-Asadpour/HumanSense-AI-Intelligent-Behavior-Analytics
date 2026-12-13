"""Per-frame pose feature extraction for activity recognition.

One fixed-order feature vector per tracked person per frame. The same layout
is used by the rule-based baseline, the LSTM model and the ML training
pipeline, so all components speak exactly the same input language.
"""

from __future__ import annotations

import numpy as np

from app.pose.geometry import (
    angle_at_point,
    bbox_aspect_ratio,
    euclidean_distance,
    torso_angle_from_vertical,
)
from app.pose.landmarks import KP, PersonPose

#: Fixed feature layout — the contract between feature extraction, the
#: rule-based classifier and the trained LSTM (input_dim = len(FEATURE_NAMES)).
FEATURE_NAMES: list[str] = [
    # normalized positions (frame-relative, 0..1)
    "shoulder_cx",
    "shoulder_cy",
    "hip_cx",
    "hip_cy",
    "bbox_cx",
    "bbox_cy",
    # body shape
    "torso_angle_norm",  # degrees / 90
    "bbox_aspect_ratio",  # clipped to [0, 3]
    "bbox_height_norm",  # bbox height / frame height
    "torso_length_norm",  # |shoulder_center - hip_center| / frame height
    "stance_width_norm",  # |ankle_L - ankle_R| / frame height
    "pose_mean_confidence",
    # Dynamics: displacement per SECOND (timestamp-based), so features do
    # not silently depend on processing fps. Units: frame-fraction / second.
    "hip_vy",
    "hip_vx",
    "bbox_center_vy",
    # joint angles (degrees / 180)
    "knee_angle_left_norm",
    "knee_angle_right_norm",
    "hip_angle_left_norm",  # shoulder-hip-knee
    "hip_angle_right_norm",
    "elbow_angle_left_norm",
    "elbow_angle_right_norm",
    # derived posture cues
    "knees_bent",  # min knee angle < 120 deg -> 1
    "head_below_hips",  # nose y > hip center y (strong fall signal)
]

INPUT_DIM = len(FEATURE_NAMES)

_FALL_SIGNAL_INDEX = FEATURE_NAMES.index("head_below_hips")


class PoseFeatureExtractor:
    """Extract the fixed-order feature vector from a pose (and previous pose)."""

    def extract(
        self,
        pose: PersonPose,
        frame_width: int,
        frame_height: int,
        previous: PersonPose | None = None,
    ) -> np.ndarray:
        fw = max(float(frame_width), 1.0)
        fh = max(float(frame_height), 1.0)

        shoulder = pose.shoulder_center
        hip = pose.hip_center
        bbox_cx = (pose.bbox[0] + pose.bbox[2]) / 2.0
        bbox_cy = (pose.bbox[1] + pose.bbox[3]) / 2.0

        # Positions normalized to frame.
        sh = (shoulder[0] / fw, shoulder[1] / fh) if shoulder else (0.5, 0.5)
        hp = (hip[0] / fw, hip[1] / fh) if hip else (0.5, 0.6)

        torso_angle = torso_angle_from_vertical(shoulder, hip) if shoulder and hip else 0.0
        aspect = min(bbox_aspect_ratio(pose.bbox), 3.0)
        bbox_h = (pose.bbox[3] - pose.bbox[1]) / fh
        torso_len = euclidean_distance(shoulder, hip) / fh if shoulder and hip else 0.0

        left_ankle = pose.point(KP.LEFT_ANKLE, 0.2)
        right_ankle = pose.point(KP.RIGHT_ANKLE, 0.2)
        stance = euclidean_distance(left_ankle, right_ankle) / fh if left_ankle and right_ankle else 0.0

        hip_vy, hip_vx, bbox_vy = self._velocities(pose, previous, fw, fh, bbox_cy)

        knee_l = self._joint_angle(pose, KP.LEFT_HIP, KP.LEFT_KNEE, KP.LEFT_ANKLE)
        knee_r = self._joint_angle(pose, KP.RIGHT_HIP, KP.RIGHT_KNEE, KP.RIGHT_ANKLE)
        hip_l = self._joint_angle(pose, KP.LEFT_SHOULDER, KP.LEFT_HIP, KP.LEFT_KNEE)
        hip_r = self._joint_angle(pose, KP.RIGHT_SHOULDER, KP.RIGHT_HIP, KP.RIGHT_KNEE)
        elbow_l = self._joint_angle(pose, KP.LEFT_SHOULDER, KP.LEFT_ELBOW, KP.LEFT_WRIST)
        elbow_r = self._joint_angle(pose, KP.RIGHT_SHOULDER, KP.RIGHT_ELBOW, KP.RIGHT_WRIST)

        nose = pose.point(KP.NOSE, 0.2)
        head_below = 1.0 if (nose and hip and nose[1] > hip[1]) else 0.0

        knees_bent = 1.0 if min(knee_l, knee_r) < 120.0 else 0.0

        features = np.array(
            [
                sh[0],
                sh[1],
                hp[0],
                hp[1],
                bbox_cx / fw,
                bbox_cy / fh,
                torso_angle / 90.0,
                aspect,
                bbox_h,
                torso_len,
                stance,
                pose.mean_confidence(),
                hip_vy,
                hip_vx,
                bbox_vy,
                knee_l / 180.0,
                knee_r / 180.0,
                hip_l / 180.0,
                hip_r / 180.0,
                elbow_l / 180.0,
                elbow_r / 180.0,
                knees_bent,
                head_below,
            ],
            dtype=np.float32,
        )
        return features

    @staticmethod
    def _velocities(
        pose: PersonPose,
        previous: PersonPose | None,
        fw: float,
        fh: float,
        bbox_cy: float,
    ) -> tuple[float, float, float]:
        if previous is None:
            return 0.0, 0.0, 0.0
        dt = max(pose.timestamp - previous.timestamp, 1e-3)
        # Frame-normalized displacement per second (fps-independent).
        cur_hip = pose.hip_center
        prev_hip = previous.hip_center
        if cur_hip and prev_hip:
            hip_vx = ((cur_hip[0] - prev_hip[0]) / fw) / dt
            hip_vy = ((cur_hip[1] - prev_hip[1]) / fh) / dt
        else:
            hip_vx = hip_vy = 0.0
        cur_cy = (pose.bbox[1] + pose.bbox[3]) / 2.0
        prev_cy = (previous.bbox[1] + previous.bbox[3]) / 2.0
        bbox_vy = ((cur_cy - prev_cy) / fh) / dt
        return (
            float(np.clip(hip_vy, -4.0, 4.0)),
            float(np.clip(hip_vx, -4.0, 4.0)),
            float(np.clip(bbox_vy, -4.0, 4.0)),
        )

    @staticmethod
    def _joint_angle(pose: PersonPose, a: int, b: int, c: int, min_confidence: float = 0.2) -> float:
        pa = pose.point(a, min_confidence)
        pb = pose.point(b, min_confidence)
        pc = pose.point(c, min_confidence)
        if not (pa and pb and pc):
            return 180.0  # straight/unknown by convention
        return angle_at_point(pa, pb, pc)


def window_summary(window: np.ndarray) -> dict[str, float]:
    """Aggregate statistics over a (T, F) feature window for the rule engine."""
    if window.ndim != 2 or window.shape[1] != INPUT_DIM:
        raise ValueError(f"window must be (T, {INPUT_DIM}), got {window.shape}")
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    return {
        "torso_angle_deg": float(np.mean(window[:, idx["torso_angle_norm"]]) * 90.0),
        "aspect_ratio": float(np.mean(window[:, idx["bbox_aspect_ratio"]])),
        "hip_vy_mean": float(np.mean(window[:, idx["hip_vy"]])),
        "hip_vy_min": float(np.min(window[:, idx["hip_vy"]])),
        "speed_mean": float(np.mean(np.abs(window[:, idx["hip_vx"]]))),
        "knee_angle_deg": float(np.mean(window[:, idx["knee_angle_left_norm"]]) * 180.0),
        "knees_bent": float(np.mean(window[:, idx["knees_bent"]])),
        "head_below_hips": float(np.mean(window[:, idx["head_below_hips"]])),
        "bbox_height_norm": float(np.mean(window[:, idx["bbox_height_norm"]])),
        "hip_cy_mean": float(np.mean(window[:, idx["hip_cy"]])),
        "pose_confidence": float(np.mean(window[:, idx["pose_mean_confidence"]])),
    }


def summarize_sequence_length(window: np.ndarray) -> int:
    return int(window.shape[0])


def features_are_finite(window: np.ndarray) -> bool:
    return bool(np.isfinite(window).all())


def clip_window(window: np.ndarray, length: int) -> np.ndarray:
    """Return exactly ``length`` rows: pad by repeating the first row."""
    if window.shape[0] >= length:
        return window[-length:]
    pad = np.repeat(window[:1], length - window.shape[0], axis=0)
    return np.concatenate([pad, window], axis=0)


def validate_window(window: np.ndarray) -> None:
    if window.ndim != 2 or window.shape[1] != INPUT_DIM:
        raise ValueError(f"expected (T, {INPUT_DIM}) window, got {window.shape}")
    if not np.isfinite(window).all():
        raise ValueError("window contains NaN or inf values")
