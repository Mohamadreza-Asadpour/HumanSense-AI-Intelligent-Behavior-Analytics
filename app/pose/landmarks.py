"""Pose landmark schema: keypoint indices, normalization, pose records.

The system standardizes on the 17-keypoint COCO layout (the native output of
YOLO-pose models). MediaPipe's 33-landmark output is mapped onto this schema
by :data:`MEDIAPIPE_TO_COCO`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.pose.geometry import BBox, midpoint


class KP:
    """COCO keypoint indices."""

    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


KEYPOINT_NAMES: dict[int, str] = {
    KP.NOSE: "nose",
    KP.LEFT_EYE: "left_eye",
    KP.RIGHT_EYE: "right_eye",
    KP.LEFT_EAR: "left_ear",
    KP.RIGHT_EAR: "right_ear",
    KP.LEFT_SHOULDER: "left_shoulder",
    KP.RIGHT_SHOULDER: "right_shoulder",
    KP.LEFT_ELBOW: "left_elbow",
    KP.RIGHT_ELBOW: "right_elbow",
    KP.LEFT_WRIST: "left_wrist",
    KP.RIGHT_WRIST: "right_wrist",
    KP.LEFT_HIP: "left_hip",
    KP.RIGHT_HIP: "right_hip",
    KP.LEFT_KNEE: "left_knee",
    KP.RIGHT_KNEE: "right_knee",
    KP.LEFT_ANKLE: "left_ankle",
    KP.RIGHT_ANKLE: "right_ankle",
}

NUM_KEYPOINTS = len(KEYPOINT_NAMES)

# Skeleton edges for drawing (index pairs into the COCO layout).
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER),
    (KP.LEFT_HIP, KP.RIGHT_HIP),
    (KP.LEFT_SHOULDER, KP.LEFT_HIP),
    (KP.RIGHT_SHOULDER, KP.RIGHT_HIP),
    (KP.LEFT_SHOULDER, KP.LEFT_ELBOW),
    (KP.LEFT_ELBOW, KP.LEFT_WRIST),
    (KP.RIGHT_SHOULDER, KP.RIGHT_ELBOW),
    (KP.RIGHT_ELBOW, KP.RIGHT_WRIST),
    (KP.LEFT_HIP, KP.LEFT_KNEE),
    (KP.LEFT_KNEE, KP.LEFT_ANKLE),
    (KP.RIGHT_HIP, KP.RIGHT_KNEE),
    (KP.RIGHT_KNEE, KP.RIGHT_ANKLE),
    (KP.NOSE, KP.LEFT_SHOULDER),
    (KP.NOSE, KP.RIGHT_SHOULDER),
)

# MediaPipe Pose landmark index -> COCO index.
MEDIAPIPE_TO_COCO: dict[int, int] = {
    0: KP.NOSE,
    2: KP.LEFT_EYE,
    5: KP.RIGHT_EYE,
    7: KP.LEFT_EAR,
    8: KP.RIGHT_EAR,
    11: KP.LEFT_SHOULDER,
    12: KP.RIGHT_SHOULDER,
    13: KP.LEFT_ELBOW,
    14: KP.RIGHT_ELBOW,
    15: KP.LEFT_WRIST,
    16: KP.RIGHT_WRIST,
    23: KP.LEFT_HIP,
    24: KP.RIGHT_HIP,
    25: KP.LEFT_KNEE,
    26: KP.RIGHT_KNEE,
    27: KP.LEFT_ANKLE,
    28: KP.RIGHT_ANKLE,
}


@dataclass(slots=True)
class PersonPose:
    """Pose landmarks for one tracked person in one frame.

    ``keypoints`` is an (17, 3) float array: x, y in *pixels* and a
    confidence/visibility score in [0, 1]. ``keypoints_normalized`` holds
    coordinates normalized to the person's bbox (0 = box left/top,
    1 = box right/bottom), making pose geometry scale-independent.
    """

    track_id: int
    keypoints: np.ndarray  # (17, 3) pixels + confidence
    bbox: BBox
    frame_id: int = -1
    timestamp: float = 0.0
    backend: str = ""
    keypoints_normalized: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.keypoints_normalized is None:
            self.keypoints_normalized = normalize_keypoints_to_bbox(self.keypoints, self.bbox)

    # ---------------------------------------------------------------- #
    # Landmark accessors (None when the landmark is missing/uncertain)
    # ---------------------------------------------------------------- #
    def point(self, index: int, min_confidence: float = 0.3) -> tuple[float, float] | None:
        if index < 0 or index >= len(self.keypoints):
            return None
        kp = self.keypoints[index]
        if float(kp[2]) < min_confidence:
            return None
        return (float(kp[0]), float(kp[1]))

    def mean_confidence(self) -> float:
        return float(np.mean(self.keypoints[:, 2]))

    @property
    def shoulder_center(self) -> tuple[float, float] | None:
        left = self.point(KP.LEFT_SHOULDER)
        right = self.point(KP.RIGHT_SHOULDER)
        if left and right:
            return midpoint(left, right)
        return left or right

    @property
    def hip_center(self) -> tuple[float, float] | None:
        left = self.point(KP.LEFT_HIP)
        right = self.point(KP.RIGHT_HIP)
        if left and right:
            return midpoint(left, right)
        return left or right

    @property
    def body_center(self) -> tuple[float, float] | None:
        return self.shoulder_center or self.hip_center

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "bbox": [round(v, 1) for v in self.bbox],
            "keypoints": [
                [round(float(x), 1), round(float(y), 1), round(float(c), 3)] for x, y, c in self.keypoints
            ],
            "backend": self.backend,
            "mean_confidence": round(self.mean_confidence(), 3),
        }


def normalize_keypoints_to_bbox(keypoints: np.ndarray, bbox: BBox) -> np.ndarray:
    """Normalize keypoint pixel coordinates into bbox-relative [0, 1] space.

    Missing/low-confidence keypoints are passed through unchanged in value
    space (they keep their raw relative position); callers filter by
    confidence separately.
    """
    x1, y1, x2, y2 = bbox
    width = max(x2 - x1, 1e-6)
    height = max(y2 - y1, 1e-6)
    normalized = keypoints.copy()
    normalized[:, 0] = (keypoints[:, 0] - x1) / width
    normalized[:, 1] = (keypoints[:, 1] - y1) / height
    return normalized


def keypoints_from_coco_array(array: Sequence[Sequence[float]], track_id: int, bbox: BBox) -> PersonPose:
    """Build a PersonPose from a (17, >=2 or 3) sequence (e.g. YOLO output)."""
    data = np.asarray(array, dtype=float)
    if data.shape[0] != NUM_KEYPOINTS:
        raise ValueError(f"expected {NUM_KEYPOINTS} keypoints, got {data.shape[0]}")
    if data.shape[1] == 2:
        data = np.column_stack([data, np.ones(len(data))])
    return PersonPose(track_id=track_id, keypoints=data[:, :3], bbox=bbox)


def visible_keypoint_count(pose: PersonPose, min_confidence: float = 0.3) -> int:
    return int(np.sum(pose.keypoints[:, 2] >= min_confidence))
