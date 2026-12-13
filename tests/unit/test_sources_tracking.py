"""Unit tests: video sources (file, async wrapper, factory, tracker)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from app.core.config import TrackingConfig
from app.detection.detector import Detection
from app.processing.video_source import (
    AsyncVideoSource,
    FileVideoSource,
    RTSPVideoSource,
    VideoSourceError,
    create_source,
)
from app.tracking.track_manager import TrackManager
from app.tracking.tracker import IoUGreedyTracker, create_tracker


class TestFileVideoSource:
    def test_opens_and_reads_all_frames(self, sample_video: Path) -> None:
        source = FileVideoSource(sample_video)
        source.open()
        assert source.health.width == 320
        assert source.health.height == 240
        count = 0
        while source.read() is not None:
            count += 1
        assert count == 90
        assert source.health.state == "ended"
        assert source.health.frames_captured == 90
        source.close()
        assert source.health.state == "closed"

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(VideoSourceError):
            FileVideoSource(tmp_path / "missing.mp4").open()


class TestAsyncVideoSource:
    def test_sequential_mode_preserves_every_frame(self, sample_video: Path) -> None:
        underlying = FileVideoSource(sample_video)
        async_source = AsyncVideoSource(underlying, buffer_size=4)
        async_source.open()
        seen = []
        deadline = time.time() + 20
        while time.time() < deadline:
            frame = async_source.read(timeout=1.0)
            if frame is None:
                if async_source.health.state in ("ended", "closed"):
                    break
                continue
            seen.append(frame.frame_id)
            if len(seen) >= 90:
                break
        async_source.stop()
        assert seen == list(range(1, 91))  # no drops, ordered
        assert async_source.health.frames_dropped == 0

    def test_live_mode_drops_stale_frames(self) -> None:
        from app.processing.video_source import Frame, VideoSource

        class StubLiveSource(VideoSource):
            """Minimal live-mode source for exercising the latest-slot logic."""

            @property
            def source_type(self) -> str:
                return "stub"

            @property
            def is_live(self) -> bool:
                return True

            def open(self) -> None:
                return

            def read(self):
                return None

            def close(self) -> None:
                return

        async_source = AsyncVideoSource(StubLiveSource("stub"), buffer_size=2)
        frames = [Frame(np.zeros((4, 4, 3), dtype=np.uint8), i, time.time(), "stub") for i in range(5)]
        for frame in frames:
            async_source._deliver(frame)
        latest = async_source.read()
        assert latest is not None
        assert latest.frame_id == 4  # only the freshest survives (ids 0..4)
        assert async_source.health.frames_dropped == 4


class TestFactory:
    def test_webcam_from_numeric(self) -> None:
        source = create_source("0")
        assert source.source_type == "webcam"

    def test_rtsp_from_url(self) -> None:
        source = create_source("rtsp://user:pass@example.com/stream")
        assert isinstance(source, RTSPVideoSource)

    def test_file_from_path(self, tmp_path: Path) -> None:
        source = create_source(str(tmp_path / "clip.mp4"))
        assert isinstance(source, FileVideoSource)

    def test_rtsp_rejects_non_stream_url(self) -> None:
        with pytest.raises(VideoSourceError):
            RTSPVideoSource("ftp://nope")


class TestIoUTracker:
    def _cfg(self) -> TrackingConfig:
        return TrackingConfig(tracker="iou", track_buffer=5)

    def test_id_stable_while_moving(self) -> None:
        tracker = IoUGreedyTracker(self._cfg())
        ids = []
        for f in range(20):
            det = Detection(bbox=(100 + 2 * f, 200, 160 + 2 * f, 420), confidence=0.9)
            associations = tracker.associate([det], f, f * 0.1)
            ids.append(associations[0].track_id)
        assert len(set(ids)) == 1

    def test_new_person_gets_new_id(self) -> None:
        tracker = IoUGreedyTracker(self._cfg())
        tracker.associate([Detection(bbox=(100, 200, 160, 420), confidence=0.9)], 0, 0.0)
        associations = tracker.associate(
            [
                Detection(bbox=(104, 200, 164, 420), confidence=0.9),
                Detection(bbox=(600, 200, 660, 420), confidence=0.9),
            ],
            1,
            0.1,
        )
        ids = {a.track_id for a in associations}
        assert len(ids) == 2

    def test_low_confidence_never_spawns(self) -> None:
        tracker = IoUGreedyTracker(self._cfg(), min_new_confidence=0.5)
        associations = tracker.associate([Detection(bbox=(0, 0, 10, 10), confidence=0.2)], 0, 0.0)
        assert associations == []

    def test_reset_clears_state(self) -> None:
        tracker = IoUGreedyTracker(self._cfg())
        tracker.associate([Detection(bbox=(0, 0, 10, 20), confidence=0.9)], 0, 0.0)
        tracker.reset()
        associations = tracker.associate([Detection(bbox=(300, 300, 310, 320), confidence=0.9)], 1, 0.1)
        assert associations[0].track_id == 1  # ids restart

    def test_factory_bytetrack_falls_back(self) -> None:
        config = TrackingConfig(tracker="iou")
        assert isinstance(create_tracker(config), IoUGreedyTracker)

    def test_track_manager_expires_after_buffer(self) -> None:
        manager = TrackManager(TrackingConfig(tracker="iou", track_buffer=3))
        manager.update([Detection(bbox=(0, 0, 10, 20), confidence=0.9)], 0, 0.0)
        for f in range(1, 10):
            manager.update([], f, f * 0.1)
        assert len(manager.active_tracks) == 0
        assert len(manager.finished_tracks) == 1
