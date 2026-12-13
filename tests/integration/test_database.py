"""Integration: database, repositories and Alembic migrations."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app.database.repositories.analytics_repository import Repositories
from app.database.session import Database
from app.events.models import Event, EventType, Severity
from sqlalchemy import text


@pytest.fixture()
def db(test_settings) -> Database:
    database = Database(test_settings)
    database.create_all()
    return database


@pytest.fixture()
def repos(db) -> Repositories:
    return Repositories(db)


class TestDatabase:
    def test_create_all_is_idempotent(self, db) -> None:
        db.create_all()
        with db.engine.connect() as conn:
            tables = {
                row[0] for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))
            }
        assert {"cameras", "videos", "behavior_events", "crowd_snapshots"} <= tables

    def test_health_check(self, db) -> None:
        assert db.health_check() is True

    def test_url_masking_hides_credentials(self, db) -> None:
        db._url = "postgresql+psycopg2://user:secret@db:5432/humansense"
        masked = db.url
        assert "secret" not in masked
        assert "***" in masked


class TestCameraRepository:
    def test_crud_roundtrip(self, repos) -> None:
        camera = repos.cameras.create("cam_1", "rtsp://example/stream", name="Front door")
        assert camera.source_type == "rtsp"
        fetched = repos.cameras.get("cam_1")
        assert fetched is not None and fetched.name == "Front door"
        repos.cameras.update("cam_1", name="Entrance", enabled=False)
        updated = repos.cameras.get("cam_1")
        assert updated.name == "Entrance"
        assert updated.enabled is False
        assert repos.cameras.delete("cam_1") is True
        assert repos.cameras.get("cam_1") is None

    def test_source_type_classification(self, repos) -> None:
        repos.cameras.create("cam_w", "0")
        repos.cameras.create("cam_f", "/videos/clip.mp4")
        assert repos.cameras.get("cam_w").source_type == "webcam"
        assert repos.cameras.get("cam_f").source_type == "file"

    def test_duplicate_id_rejected(self, repos) -> None:
        from app.core.exceptions import StateError

        repos.cameras.create("dup", "x")
        with pytest.raises(StateError):
            repos.cameras.create("dup", "y")
        assert len(repos.cameras.list_cameras()) == 1


class TestEventRepository:
    def _event(self, camera="cam_1", event_type=EventType.UNUSUAL_MOVEMENT, severity=Severity.LOW, ts=None):
        return Event(
            event_type=event_type,
            camera_id=camera,
            track_id=1,
            severity=severity,
            timestamp=(ts or datetime.now(timezone.utc)).isoformat(),
        )

    def test_insert_and_list(self, repos) -> None:
        repos.events.insert_event(self._event())
        repos.events.insert_event(
            self._event(camera="cam_2", event_type=EventType.FALL_CONFIRMED, severity=Severity.CRITICAL)
        )
        rows, total = repos.events.list_events()
        assert total == 2
        assert rows[0].event_type in {"unusual_movement", "fall_confirmed"}

    def test_filters(self, repos) -> None:
        repos.events.insert_event(self._event())
        repos.events.insert_event(self._event(camera="cam_2"))
        rows, total = repos.events.list_events(camera_id="cam_2")
        assert total == 1 and rows[0].camera_id == "cam_2"
        rows, total = repos.events.list_events(event_type="fall_confirmed")
        assert total == 0

    def test_pagination_ordering(self, repos) -> None:
        for i in range(5):
            ts = datetime.now(timezone.utc) + timedelta(seconds=i)
            repos.events.insert_event(self._event(ts=ts))
        rows, total = repos.events.list_events(limit=2, offset=0)
        assert total == 5 and len(rows) == 2
        rows, _ = repos.events.list_events(limit=2, offset=3)
        assert len(rows) == 2

    def test_statistics_aggregates(self, repos) -> None:
        repos.events.insert_event(
            self._event(event_type=EventType.FALL_CONFIRMED, severity=Severity.CRITICAL)
        )
        repos.events.insert_event(self._event())
        stats = repos.events.statistics(hours=24.0)
        assert stats["total_events"] == 2
        assert stats["fall_events"] == 1
        assert stats["by_type"].get("unusual_movement") == 1
        assert stats["by_severity"].get("critical") == 1

    def test_get_by_id(self, repos) -> None:
        event = self._event()
        repos.events.insert_event(event)
        row = repos.events.get(event.event_id)
        assert row is not None
        assert repos.events.get("nope") is None


class TestOtherRepositories:
    def test_video_repository(self, repos) -> None:
        video = repos.videos.create(
            original_name="a.mp4",
            stored_name="x.mp4",
            path="/tmp/x.mp4",
            size_bytes=1000,
            width=320,
            height=240,
            fps=30.0,
            duration_seconds=3.0,
        )
        assert video.status == "uploaded"
        repos.videos.update_status(video.id, "processed")
        assert repos.videos.get(video.id).status == "processed"
        rows, total = repos.videos.list_videos()
        assert total == 1
        removed = repos.videos.delete(video.id)
        assert removed.id == video.id

    def test_session_lifecycle(self, repos) -> None:
        session = repos.sessions.start_session(
            camera_id="cam_1", video_id=None, source_type="camera", config_snapshot={}
        )
        assert session.status == "running"
        repos.sessions.finish_session(session.id, "completed", 500)
        finished = repos.sessions.get(session.id)
        assert finished.status == "completed"
        assert finished.frames_processed == 500
        assert finished.ended_at is not None

    def test_activity_and_crowd_persistence(self, repos, db) -> None:
        now = datetime.now(timezone.utc)
        repos.activities.record(
            camera_id="cam_1",
            track_id=1,
            activity="walking",
            confidence=0.9,
            classifier="lstm",
            started_at=now,
            ended_at=now,
        )
        repos.crowd.insert_snapshot(
            camera_id="cam_1",
            captured_at=now,
            total_count=3,
            overall_level="medium",
            zones=[{"zone_id": "z", "person_count": 3}],
        )
        repos.tracks.record_track(
            camera_id="cam_1",
            track_id=1,
            first_seen=now,
            last_seen=now,
            frames_tracked=42,
            activity_summary={},
            movement_summary={},
        )
        repos.detections.insert_sample(
            camera_id="cam_1",
            frame_id=1,
            track_id=1,
            timestamp=now,
            bbox=[0, 0, 10, 20],
            confidence=0.9,
        )
        assert repos.activities.distribution(hours=1.0) == {"walking": 1}
        assert len(repos.crowd.history(camera_id="cam_1", hours=1.0)) == 1
        assert repos.detections.count_for_camera("cam_1") == 1

    def test_analytics_metric_latest(self, repos) -> None:
        repos.analytics.record(scope="camera", scope_id="cam_1", metric_key="fps", value={"v": 1})
        repos.analytics.record(scope="camera", scope_id="cam_1", metric_key="fps", value={"v": 2})
        latest = repos.analytics.latest("camera", "cam_1", "fps")
        assert latest.value["v"] == 2


class TestAlembicMigrations:
    def test_migrations_apply_cleanly(self, tmp_path: Path, monkeypatch) -> None:
        import os
        import subprocess
        import sys

        db_path = tmp_path / "migration_test.db"
        env = os.environ.copy()
        env["HUMANSENSE_DATABASE__URL"] = f"sqlite:///{db_path}"
        repo_root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr or result.stdout
        from sqlalchemy import create_engine

        engine = create_engine(f"sqlite:///{db_path}")
        with engine.connect() as conn:
            tables = {
                row[0] for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))
            }
        assert "behavior_events" in tables
        engine.dispose()
