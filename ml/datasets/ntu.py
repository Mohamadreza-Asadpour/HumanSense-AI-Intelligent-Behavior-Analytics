"""NTU RGB+D 120 skeleton dataset loader.

NTU RGB+D 120 (Liu et al., 2019; successor of NTU RGB+D 60) provides 3D
skeleton sequences for 120 action classes. Access requires registration on
the authors' site and agreement with the dataset license — files are NOT
redistributed with this project and this loader downloads nothing. See
docs/DATASETS.md for access instructions.

Supported inputs
----------------
1. The officially distributed ``.skeleton`` files (plain text; each frame
   lists 25 joints as ``x y z depth``), e.g. extracted from
   ``nturgbd+_skeletons_s001_s017.zip``.
2. A preprocessed ``.npz``/``.npy`` array of shape ``(N, T, 25, 3+)``.

NTU 25-joint order (documented in the dataset's README) is mapped onto the
COCO-17 layout used platform-wide; unmapped NTU joints are dropped.

ACTION LABELS: NTU action ids are dataset-version specific. ``action_map``
MUST be provided by you, mapping NTU action id -> one of the platform's
activity labels, using the official action list shipped with your dataset
copy. Do not trust third-party id lists blindly — verify against
``Samples/ActionLabel.txt`` (NTU-60) or ``action_lbl_120.txt``-style files
that come with NTU-120. Actions absent from the map are skipped.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from app.activity.feature_extractor import PoseFeatureExtractor
from app.pose.landmarks import KP, NUM_KEYPOINTS, PersonPose

from ml.datasets.base import ActivityDataset, WindowSample

FRAME_WIDTH = 960
FRAME_HEIGHT = 540
FPS = 30.0  # NTU skeleton capture rate

#: NTU joint index (0-based) -> platform COCO keypoint index.
NTU_JOINT_MAP: dict[int, int] = {
    3: KP.NOSE,  # head
    4: KP.LEFT_SHOULDER,
    5: KP.LEFT_ELBOW,
    6: KP.LEFT_WRIST,
    8: KP.RIGHT_SHOULDER,
    9: KP.RIGHT_ELBOW,
    10: KP.RIGHT_WRIST,
    12: KP.LEFT_HIP,
    13: KP.LEFT_KNEE,
    14: KP.LEFT_ANKLE,
    16: KP.RIGHT_HIP,
    17: KP.RIGHT_KNEE,
    18: KP.RIGHT_ANKLE,
}

DEFAULT_SEQUENCE_LENGTH = 32
DEFAULT_STRIDE = 8


def parse_skeleton_file(path: Path) -> np.ndarray:
    """Parse one NTU ``.skeleton`` file into a (T, 25, 4) float array."""
    lines = path.read_text().strip().splitlines()
    frame_count = int(lines[0].split()[0])
    frames: list[np.ndarray] = []
    offset = 1
    for _ in range(frame_count):
        joints = int(lines[offset].split()[0])
        values: list[float] = []
        line_index = offset + 1
        while len(values) < joints * 4:
            values.extend(float(v) for v in lines[line_index].split())
            line_index += 1
        frames.append(np.array(values[: joints * 4], dtype=float).reshape(joints, 4))
        offset = line_index
    return np.stack(frames)


def ntu_to_platform_pose(frame_joints: np.ndarray, scale: tuple[float, float, float, float]) -> PersonPose:
    """Map one NTU frame (25, 4) to a platform PersonPose (pixel space)."""
    x_min, y_min, x_span, y_span = scale
    keypoints = np.zeros((NUM_KEYPOINTS, 3), dtype=float)
    for ntu_index, coco_index in NTU_JOINT_MAP.items():
        x, y = frame_joints[ntu_index][0], frame_joints[ntu_index][1]
        keypoints[coco_index] = (
            x_min + x * x_span,
            y_min + y * y_span,
            0.9,  # NTU skeletons have no per-joint confidence; assume visible
        )
    # A pseudo-bbox covering the mapped keypoints (with margin).
    visible = keypoints[keypoints[:, 2] > 0][:, :2]
    x1, y1 = visible.min(axis=0) - 12
    x2, y2 = visible.max(axis=0) + 12
    return PersonPose(
        track_id=0,
        keypoints=keypoints,
        bbox=(x1, y1, x2, y2),
        backend="ntu-mapped",
    )


def _sequence_scale(sequence: np.ndarray) -> tuple[float, float, float, float]:
    xs = sequence[:, :, 0]
    ys = sequence[:, :, 1]
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    margin = 40.0
    return (
        margin,
        FRAME_HEIGHT * 0.2,
        (FRAME_WIDTH - 2 * margin) / x_span,
        (FRAME_HEIGHT * 0.75) / y_span,
    )


class NtuSkeletonDataset(ActivityDataset):
    """Windows extracted from NTU ``.skeleton`` files or preprocessed arrays."""

    name = "ntu-rgbd"

    def __init__(
        self,
        data_path: str | Path,
        action_map: dict[int, str],
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
        stride: int = DEFAULT_STRIDE,
        max_samples: int = 5000,
    ) -> None:
        self._path = Path(data_path)
        self._action_map = {int(k): v for k, v in action_map.items()}
        self._sequence_length = sequence_length
        self._stride = max(1, stride)
        self._max_samples = max_samples
        self._extractor = PoseFeatureExtractor()

    def load(self) -> list[WindowSample]:
        sequences = self._load_sequences()
        samples: list[WindowSample] = []
        for sequence, label in sequences:
            if sequence.shape[0] < self._sequence_length:
                continue
            scale = _sequence_scale(sequence)
            window_positions = range(0, sequence.shape[0] - self._sequence_length + 1, self._stride)
            for start in window_positions:
                window = sequence[start : start + self._sequence_length]
                features = self._extract_window(window, scale)
                if not np.isfinite(features).all():
                    continue
                samples.append(WindowSample(features=features, label=label))
                if len(samples) >= self._max_samples:
                    return samples
        return samples

    def _extract_window(self, window: np.ndarray, scale: tuple[float, float, float, float]) -> np.ndarray:
        rows = []
        previous = None
        dt = 1.0 / FPS
        for f, frame_joints in enumerate(window):
            pose = ntu_to_platform_pose(frame_joints, scale)
            pose.timestamp = f * dt
            rows.append(self._extractor.extract(pose, FRAME_WIDTH, FRAME_HEIGHT, previous))
            previous = pose
        return np.stack(rows).astype(np.float32)

    def _load_sequences(self) -> list[tuple[np.ndarray, str]]:
        sequences: list[tuple[np.ndarray, str]] = []
        if self._path.is_dir():
            for path in sorted(self._path.glob("*.skeleton")):
                # NTU file names encode action: SsssCcccPpppRrrrAaaar.skeleton
                action_id = self._action_id_from_name(path.stem)
                label = self._action_map.get(action_id) if action_id is not None else None
                if label is None:
                    continue
                sequences.append((parse_skeleton_file(path), label))
        elif self._path.suffix in {".npy", ".npz"}:
            data = np.load(self._path, allow_pickle=True)
            if self._path.suffix == ".npz":
                joints = data["joints"]
                actions = data["actions"]
            else:
                joints = data
                actions = None
            for i in range(len(joints)):
                action_id = int(actions[i]) if actions is not None else -1
                label = self._action_map.get(action_id)
                if label is None:
                    continue
                sequences.append((np.asarray(joints[i], dtype=float), label))
        if not sequences:
            raise FileNotFoundError(
                f"No usable NTU sequences under {self._path}. Provide registered"
                " dataset files and a verified action_map — see docs/DATASETS.md."
            )
        return sequences

    @staticmethod
    def _action_id_from_name(stem: str) -> int | None:
        # Official NTU stems concatenate fields without separators
        # (SsssCcccPpppRrrrAaaa — action id is the trailing A<digits> field).
        # Underscore-separated variants are accepted for preprocessed copies.
        match = re.search(r"A(\d+)$", stem)
        return int(match.group(1)) if match else None
