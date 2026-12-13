"""Synthetic pose-sequence dataset generator.

Generates physically-motivated synthetic human poses (skeleton animation),
pushes them through the REAL :class:`PoseFeatureExtractor` pipeline, and
labels each window. Because samples are produced by the same feature
pipeline the live system uses, a model trained on this dataset is directly
runnable end-to-end.

HONESTY NOTE (repeated in docs/MODELS.md): this dataset is for validating
the training pipeline, the model architecture, and the serving path. Metrics
measured on it characterize the synthetic domain — they are NOT real-world
performance numbers. For real-world training use NTU RGB+D 120 (see
:mod:`ml.datasets.ntu`) or your own labeled recordings.
"""

from __future__ import annotations

import numpy as np
from app.activity.feature_extractor import PoseFeatureExtractor
from app.activity.models.lstm_model import ACTIVITY_CLASSES
from app.pose.landmarks import KP, NUM_KEYPOINTS, PersonPose

from ml.datasets.base import ActivityDataset, WindowSample

FRAME_WIDTH = 960
FRAME_HEIGHT = 540
FPS = 10.0


class SkeletonAnimator:
    """Builds synthetic COCO poses from simple kinematic parameters."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self.body_height = FRAME_HEIGHT * 0.7
        self.x = FRAME_WIDTH * 0.5

    def pose(self, upright: bool, timestamp: float, params: dict | None = None) -> PersonPose:
        params = params or {}
        h = params.get("height", self.body_height)
        w = h * params.get("width_ratio", 0.3)
        ground = FRAME_HEIGHT * 0.95
        x1 = self.x - w / 2
        y1 = ground - h
        bbox = (x1, y1, x1 + w, ground)
        kps = np.zeros((NUM_KEYPOINTS, 3), dtype=float)
        jitter = params.get("jitter", 1.5)

        if upright and params.get("seated"):
            # Seated side-view: upright torso, knees forward, ankles down.
            cx = (x1 + x1 + w) / 2
            shoulder_y = y1 + 0.15 * h
            hip_y = y1 + 0.55 * h
            head_drop = params.get("head_drop", 0.0)
            points = {
                KP.NOSE: (cx + 0.05 * w, y1 + 0.02 * h + head_drop * h),
                KP.LEFT_SHOULDER: (cx - 0.14 * w, shoulder_y),
                KP.RIGHT_SHOULDER: (cx + 0.14 * w, shoulder_y),
                KP.LEFT_ELBOW: (cx - 0.22 * w, y1 + 0.35 * h),
                KP.RIGHT_ELBOW: (cx + 0.22 * w, y1 + 0.35 * h),
                KP.LEFT_WRIST: (cx - 0.20 * w, y1 + 0.5 * h),
                KP.RIGHT_WRIST: (cx + 0.20 * w, y1 + 0.5 * h),
                KP.LEFT_HIP: (cx - 0.10 * w, hip_y),
                KP.RIGHT_HIP: (cx + 0.10 * w, hip_y),
                # Knees forward at ~hip height, ankles down to the ground.
                KP.LEFT_KNEE: (cx + 0.55 * w, hip_y + 0.05 * h),
                KP.RIGHT_KNEE: (cx + 0.60 * w, hip_y + 0.02 * h),
                KP.LEFT_ANKLE: (cx + 0.52 * w, y1 + 0.97 * h),
                KP.RIGHT_ANKLE: (cx + 0.58 * w, y1 + 0.95 * h),
            }
        elif upright:
            cx = (x1 + x1 + w) / 2
            shoulder_y = y1 + 0.22 * h
            hip_y = y1 + 0.55 * h
            knee_y = y1 + 0.78 * h
            ankle_y = y1 + 0.97 * h
            shoulder_spread = params.get("shoulder_spread", 0.18) * w
            hip_spread = params.get("hip_spread", 0.12) * w
            lean = params.get("lean", 0.0) * h
            points = {
                KP.NOSE: (cx + 0.3 * lean, y1 + 0.05 * h),
                KP.LEFT_SHOULDER: (cx - shoulder_spread + lean * 0.6, shoulder_y),
                KP.RIGHT_SHOULDER: (cx + shoulder_spread + lean * 0.6, shoulder_y),
                KP.LEFT_HIP: (cx - hip_spread, hip_y),
                KP.RIGHT_HIP: (cx + hip_spread, hip_y),
                KP.LEFT_KNEE: (cx - hip_spread, knee_y),
                KP.RIGHT_KNEE: (cx + hip_spread, knee_y),
                KP.LEFT_ANKLE: (cx - hip_spread + params.get("ankle_shift", 0.0) * w, ankle_y),
                KP.RIGHT_ANKLE: (cx + hip_spread + params.get("ankle_shift", 0.0) * w, ankle_y),
            }
            # Elbows bend forward with a configurable arm swing.
            arm_swing = params.get("arm_swing", 0.0) * w
            points[KP.LEFT_ELBOW] = (
                cx - shoulder_spread - 0.5 * arm_swing - 2,
                (shoulder_y + hip_y) / 2,
            )
            points[KP.RIGHT_ELBOW] = (
                cx + shoulder_spread + 0.5 * arm_swing + 2,
                (shoulder_y + hip_y) / 2,
            )
            points[KP.LEFT_WRIST] = (cx - shoulder_spread - arm_swing, hip_y - 0.05 * h)
            points[KP.RIGHT_WRIST] = (cx + shoulder_spread + arm_swing, hip_y - 0.05 * h)
        else:
            cy = y1 + params.get("lying_center", 0.5) * h
            points = {
                KP.NOSE: (x1 + 0.05 * w, cy + params.get("head_drop", 0.0) * h),
                KP.LEFT_SHOULDER: (x1 + 0.30 * w, cy - 0.05 * h),
                KP.RIGHT_SHOULDER: (x1 + 0.30 * w, cy + 0.05 * h),
                KP.LEFT_ELBOW: (x1 + 0.45 * w, cy - 0.10 * h),
                KP.RIGHT_ELBOW: (x1 + 0.45 * w, cy + 0.10 * h),
                KP.LEFT_WRIST: (x1 + 0.58 * w, cy - 0.06 * h),
                KP.RIGHT_WRIST: (x1 + 0.58 * w, cy + 0.06 * h),
                KP.LEFT_HIP: (x1 + 0.65 * w, cy - 0.05 * h),
                KP.RIGHT_HIP: (x1 + 0.65 * w, cy + 0.05 * h),
                KP.LEFT_KNEE: (x1 + 0.85 * w, cy - 0.04 * h),
                KP.RIGHT_KNEE: (x1 + 0.85 * w, cy + 0.04 * h),
                KP.LEFT_ANKLE: (x1 + 0.97 * w, cy),
                KP.RIGHT_ANKLE: (x1 + 0.98 * w, cy + 0.02 * h),
            }

        for index, (x, y) in points.items():
            kps[index] = (
                x + self._rng.normal(0, jitter),
                y + self._rng.normal(0, jitter),
                float(np.clip(self._rng.normal(0.95, 0.02), 0.6, 1.0)),
            )
        return PersonPose(track_id=0, keypoints=kps, bbox=bbox, timestamp=timestamp, backend="synthetic")


def _walk_params(frame: int, speed_px: float, bob: float, rng: np.random.Generator) -> dict:
    phase = 2 * np.pi * frame / 8.0
    return {
        "jitter": 2.4,
        "arm_swing": 0.25 + 0.15 * np.sin(phase),
        "ankle_shift": 0.18 * np.sin(phase),
        "height_ratio": 1.0,
        "bob_px": bob * abs(np.sin(phase)),
    }


class SyntheticActivityDataset(ActivityDataset):
    """Generates labeled windows for all seven activities."""

    name = "synthetic-v1"

    def __init__(
        self,
        samples_per_class: int = 60,
        sequence_length: int = 32,
        seed: int = 7,
    ) -> None:
        self.samples_per_class = samples_per_class
        self.sequence_length = sequence_length
        self._seed = seed
        self._extractor = PoseFeatureExtractor()

    def load(self) -> list[WindowSample]:
        rng = np.random.default_rng(self._seed)
        samples: list[WindowSample] = []
        generators = {
            "standing": self._standing,
            "walking": self._walking,
            "running": self._running,
            "sitting": self._sitting,
            "lying": self._lying,
            "bending": self._bending,
            "falling": self._falling,
        }
        for label in ACTIVITY_CLASSES:
            generator = generators[label]
            for _ in range(self.samples_per_class):
                window = generator(rng)
                samples.append(WindowSample(features=window, label=label))
        return samples

    # ------------------------------------------------------------------ #
    def _extract_window(self, poses: list[PersonPose], rng: np.random.Generator) -> np.ndarray:
        rows = []
        previous = None
        for pose in poses:
            rows.append(self._extractor.extract(pose, FRAME_WIDTH, FRAME_HEIGHT, previous))
            previous = pose
        return np.stack(rows).astype(np.float32)

    def _standing(self, rng: np.random.Generator) -> np.ndarray:
        animator = SkeletonAnimator(rng)
        animator.x = rng.uniform(0.2, 0.8) * FRAME_WIDTH
        poses = []
        for f in range(self.sequence_length):
            animator.x += rng.normal(0, 0.6)  # tiny sway
            poses.append(animator.pose(upright=True, timestamp=f / FPS, params={"jitter": 3.0}))
        return self._extract_window(poses, rng)

    def _walking(self, rng: np.random.Generator) -> np.ndarray:
        animator = SkeletonAnimator(rng)
        animator.x = rng.uniform(0.1, 0.3) * FRAME_WIDTH
        speed = rng.uniform(24.0, 36.0)  # px/frame ~ 1.2-1.6 m/s at this scale
        poses = []
        for f in range(self.sequence_length):
            animator.x += speed + rng.normal(0, 1.0)
            params = _walk_params(f, speed, 3.0, rng)
            poses.append(animator.pose(upright=True, timestamp=f / FPS, params=params))
        return self._extract_window(poses, rng)

    def _running(self, rng: np.random.Generator) -> np.ndarray:
        animator = SkeletonAnimator(rng)
        animator.x = rng.uniform(0.05, 0.2) * FRAME_WIDTH
        speed = rng.uniform(65.0, 90.0)  # px/frame ~ 3-4 m/s
        poses = []
        for f in range(self.sequence_length):
            animator.x += speed + rng.normal(0, 2.0)
            phase = 2 * np.pi * f / 5.0
            poses.append(
                animator.pose(
                    upright=True,
                    timestamp=f / FPS,
                    params={
                        "jitter": 2.0,
                        "arm_swing": 0.4 + 0.2 * np.sin(phase),
                        "ankle_shift": 0.3 * np.sin(phase),
                        "lean": 0.04,
                    },
                )
            )
        return self._extract_window(poses, rng)

    def _sitting(self, rng: np.random.Generator) -> np.ndarray:
        animator = SkeletonAnimator(rng)
        animator.x = rng.uniform(0.2, 0.8) * FRAME_WIDTH
        poses = []
        for f in range(self.sequence_length):
            poses.append(
                animator.pose(
                    upright=True,
                    timestamp=f / FPS,
                    params={"height": animator.body_height * 0.62, "jitter": 2.6},
                )
            )
        return self._extract_window(poses, rng)

    def _lying(self, rng: np.random.Generator) -> np.ndarray:
        animator = SkeletonAnimator(rng)
        animator.x = rng.uniform(0.25, 0.75) * FRAME_WIDTH
        poses = []
        box_height = animator.body_height * rng.uniform(0.3, 0.42)
        for f in range(self.sequence_length):
            poses.append(
                animator.pose(
                    upright=False,
                    timestamp=f / FPS,
                    params={
                        "height": box_height,
                        "width_ratio": 2.4,  # horizontal bbox, like a lying body
                        "jitter": 2.4,
                        "head_drop": rng.uniform(0.0, 0.06),
                    },
                )
            )
        return self._extract_window(poses, rng)

    def _bending(self, rng: np.random.Generator) -> np.ndarray:
        animator = SkeletonAnimator(rng)
        animator.x = rng.uniform(0.2, 0.8) * FRAME_WIDTH
        poses = []
        for f in range(self.sequence_length):
            poses.append(
                animator.pose(
                    upright=True,
                    timestamp=f / FPS,
                    params={"lean": rng.uniform(0.15, 0.45), "jitter": 2.4},
                )
            )
        return self._extract_window(poses, rng)

    def _falling(self, rng: np.random.Generator) -> np.ndarray:
        animator = SkeletonAnimator(rng)
        animator.x = rng.uniform(0.2, 0.6) * FRAME_WIDTH
        poses = []
        fall_start = max(4, self.sequence_length // 3)
        drop_frames = 4
        ground_h = animator.body_height * 0.35
        standing_h = animator.body_height
        for f in range(self.sequence_length):
            if f < fall_start:
                poses.append(animator.pose(upright=True, timestamp=f / FPS, params={"jitter": 1.2}))
                continue
            progress = min((f - fall_start) / drop_frames, 1.0)
            h = standing_h + (ground_h - standing_h) * progress
            animator.x += 4 * progress
            poses.append(
                animator.pose(
                    upright=progress < 0.55,
                    timestamp=f / FPS,
                    params={"height": h, "jitter": 1.6, "lying_center": 0.5},
                )
            )
        return self._extract_window(poses, rng)
