"""Shared pytest fixtures: isolated settings, synthetic video, mocks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from app.core.config import AppConfig, load_settings
from app.detection.detector import Detection, MockDetector


def make_test_settings(**overrides) -> AppConfig:
    return load_settings(
        "development",
        config_dir=Path(__file__).resolve().parents[1] / "config",
        overrides=overrides,
    )


@pytest.fixture()
def test_settings(tmp_path: Path) -> AppConfig:
    """Fully isolated settings: tmp database, tmp dirs, deterministic."""
    return make_test_settings(
        database={"url": f"sqlite:///{tmp_path / 'test.db'}"},
        logging={"log_dir": str(tmp_path / "logs"), "rotating_file": False},
        storage={
            "data_dir": str(tmp_path / "data"),
            "uploads_dir": str(tmp_path / "data" / "uploads"),
            "max_upload_mb": 10,
        },
        processing={
            "snapshot_dir": str(tmp_path / "snapshots"),
            "target_fps": 1000.0,
        },
        crowd={
            "density_levels": {"low": 3, "medium": 8, "high": 15},
            "zones": [
                {
                    "id": "left_half",
                    "name": "Left half",
                    "polygon": [[0, 0], [480, 0], [480, 540], [0, 540]],
                }
            ],
        },
    )


@pytest.fixture()
def sample_video(tmp_path: Path) -> Path:
    """A small deterministic MP4 (90 frames, 320x240) with two moving boxes."""
    path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    assert writer.isOpened()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = (40, 40, 40)
    for i in range(90):
        f = frame.copy()
        cv2.rectangle(f, (20 + i * 2, 150), (60 + i * 2, 230), (200, 180, 160), -1)
        cv2.rectangle(f, (200 - i, 60), (240 - i, 140), (160, 200, 180), -1)
        writer.write(f)
    writer.release()
    return path


@pytest.fixture()
def mock_detector() -> MockDetector:
    return MockDetector(num_people=2, frame_size=(960, 540))


@pytest.fixture()
def two_detections() -> list[Detection]:
    return [
        Detection(bbox=(100.0, 100.0, 160.0, 300.0), confidence=0.9),
        Detection(bbox=(400.0, 110.0, 460.0, 310.0), confidence=0.8),
    ]
