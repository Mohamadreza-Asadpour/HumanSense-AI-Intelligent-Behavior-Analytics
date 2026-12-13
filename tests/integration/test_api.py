"""Integration: FastAPI endpoints (TestClient, isolated settings)."""

from __future__ import annotations

import pytest
from app.main import create_app
from app.processing.persistence import PipelinePersistence
from fastapi.testclient import TestClient


@pytest.fixture()
def client(test_settings, monkeypatch):
    """App with a mocked pipeline builder so camera start needs no weights."""
    app = create_app(settings=test_settings)
    with TestClient(app) as test_client:
        manager = app.state.manager
        _shared_bus[0] = app.state.bus
        _shared_persistence[0] = PipelinePersistence(app.state.repositories)
        monkeypatch.setattr(
            manager,
            "build_pipeline",
            lambda camera_id, **kwargs: _mock_pipeline(test_settings, camera_id, **kwargs),
        )
        yield test_client


_shared_bus = [None]
_shared_persistence = [None]


def _mock_pipeline(settings, camera_id, **kwargs):
    from app.activity.classifier import RuleBasedActivityClassifier
    from app.detection.detector import MockDetector
    from app.pose.pose_estimator import NoPoseEstimator
    from app.processing.pipeline import FramePipeline
    from app.tracking.tracker import IoUGreedyTracker

    return FramePipeline(
        camera_id=camera_id,
        settings=settings,
        bus=_shared_bus[0],
        detector=MockDetector(num_people=2),
        tracker=IoUGreedyTracker(settings.tracking),
        pose_estimator=NoPoseEstimator(),
        activity_classifier=RuleBasedActivityClassifier(),
        persistence=_shared_persistence[0],
        session_id=kwargs.get("session_id"),
    )


class TestSystemEndpoints:
    def test_health(self, client) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["version"]

    def test_system_status(self, client) -> None:
        body = client.get("/api/v1/system/status").json()
        assert body["database"] == "connected"
        assert body["status"] in {"healthy", "degraded"}
        assert "uptime_seconds" in body

    def test_system_metrics(self, client) -> None:
        body = client.get("/api/v1/system/metrics").json()
        assert "processing_fps" in body
        assert "latency_ms" in body
        assert "models" in body


class TestCameraEndpoints:
    def test_create_list_get(self, client) -> None:
        created = client.post(
            "/api/v1/cameras",
            json={"id": "cam_a", "name": "A", "source": "0", "target_fps": 5.0},
        )
        assert created.status_code == 201
        listed = client.get("/api/v1/cameras").json()
        assert listed["total"] == 1
        assert listed["cameras"][0]["id"] == "cam_a"
        fetched = client.get("/api/v1/cameras/cam_a").json()
        assert fetched["source_type"] == "webcam"

    def test_duplicate_camera_conflict(self, client) -> None:
        client.post("/api/v1/cameras", json={"id": "dup", "source": "0"})
        response = client.post("/api/v1/cameras", json={"id": "dup", "source": "1"})
        assert response.status_code == 409

    def test_get_unknown_camera_404(self, client) -> None:
        assert client.get("/api/v1/cameras/ghost").status_code == 404

    def test_invalid_camera_payload_422(self, client) -> None:
        response = client.post("/api/v1/cameras", json={"id": "x", "target_fps": 500.0})
        assert response.status_code == 422

    def test_start_stop_lifecycle(self, client, sample_video) -> None:
        client.post("/api/v1/cameras", json={"id": "cam_live", "source": str(sample_video)})
        started = client.post("/api/v1/cameras/cam_live/start")
        assert started.status_code == 200
        assert started.json()["ok"] is True

        cameras = client.get("/api/v1/cameras").json()
        assert cameras["cameras"][0]["running"] is True

        stopped = client.post("/api/v1/cameras/cam_live/stop")
        assert stopped.status_code == 200
        assert client.get("/api/v1/cameras/cam_live").json()["running"] is False

    def test_stop_not_running_conflict(self, client) -> None:
        client.post("/api/v1/cameras", json={"id": "cam_idle", "source": "0"})
        response = client.post("/api/v1/cameras/cam_idle/stop")
        assert response.status_code == 409

    def test_delete_running_camera_stops_first(self, client) -> None:
        client.post("/api/v1/cameras", json={"id": "cam_tmp", "source": "0"})
        client.post("/api/v1/cameras/cam_tmp/start")
        deleted = client.delete("/api/v1/cameras/cam_tmp")
        assert deleted.status_code == 200
        assert client.get("/api/v1/cameras/cam_tmp").status_code == 404

    def test_update_camera(self, client) -> None:
        client.post("/api/v1/cameras", json={"id": "cam_u", "source": "0", "name": "old"})
        updated = client.patch("/api/v1/cameras/cam_u", json={"name": "new", "enabled": False})
        assert updated.json()["name"] == "new"
        assert updated.json()["enabled"] is False


class TestVideoEndpoints:
    def test_list_empty(self, client) -> None:
        body = client.get("/api/v1/videos").json()
        assert body == {"videos": [], "total": 0}

    def test_get_missing_video_404(self, client) -> None:
        assert client.get("/api/v1/videos/none").status_code == 404

    def test_upload_rejects_bad_extension(self, client) -> None:
        response = client.post(
            "/api/v1/videos/upload",
            files={"file": ("evil.exe", b"MZ...", "application/octet-stream")},
        )
        assert response.status_code == 400

    def test_upload_rejects_non_video_content(self, client, tmp_path) -> None:
        payload = b"definitely not a video" * 100
        response = client.post(
            "/api/v1/videos/upload",
            files={"file": ("fake.mp4", payload, "video/mp4")},
        )
        assert response.status_code == 400

    def test_upload_valid_video(self, client, sample_video) -> None:
        content = sample_video.read_bytes()
        response = client.post(
            "/api/v1/videos/upload",
            files={"file": ("clip.mp4", content, "video/mp4")},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["width"] == 320
        assert body["fps"] == pytest.approx(30.0)
        video_id = body["id"]
        fetched = client.get(f"/api/v1/videos/{video_id}")
        assert fetched.status_code == 200
        assert client.delete(f"/api/v1/videos/{video_id}").status_code == 200


class TestDetectionEndpoints:
    def test_status_reports_config(self, client) -> None:
        body = client.get("/api/v1/detection/status").json()
        assert body["tracker"] == "bytetrack"
        assert body["pose_backend"] == "yolo-pose"
        assert "activity_classifier_source" in body

    def test_config_update(self, client) -> None:
        response = client.post(
            "/api/v1/detection/config",
            json={"confidence": 0.6, "iou_threshold": 0.5},
        )
        assert response.status_code == 200
        assert response.json()["confidence"] == 0.6


class TestAnalyticsEndpoints:
    def test_overview(self, client) -> None:
        body = client.get("/api/v1/analytics/overview").json()
        assert body["cameras_total"] == 0
        assert "classifier_source" in body

    def test_activities_crowd_movement_falls(self, client) -> None:
        assert client.get("/api/v1/analytics/activities").status_code == 200
        crowd = client.get("/api/v1/analytics/crowd").json()
        assert "note" in crowd  # bbox-approximation disclaimer
        movement = client.get("/api/v1/analytics/movement").json()
        assert "note" in movement
        falls = client.get("/api/v1/analytics/falls").json()
        assert falls["total"] == 0


class TestEventEndpoints:
    def test_empty_list(self, client) -> None:
        body = client.get("/api/v1/events").json()
        assert body["events"] == [] and body["total"] == 0

    def test_filters_and_pagination_params_accepted(self, client) -> None:
        response = client.get(
            "/api/v1/events",
            params={"event_type": "fall_confirmed", "severity": "critical", "limit": 5, "offset": 0},
        )
        assert response.status_code == 200

    def test_statistics_shape(self, client) -> None:
        body = client.get("/api/v1/events/statistics").json()
        assert {"window_hours", "total_events", "fall_events", "by_type", "by_severity"} <= set(body)

    def test_missing_event_404(self, client) -> None:
        assert client.get("/api/v1/events/nope").status_code == 404


class TestErrorHandling:
    def test_domain_error_shape(self, client) -> None:
        response = client.post("/api/v1/cameras/ghost/start")
        assert response.status_code == 404
        # Domain errors carry code/message/details.
        body = response.json()
        assert "detail" in body or "message" in body

    def test_openapi_available(self, client) -> None:
        schema = client.get("/openapi.json")
        assert schema.status_code == 200
        paths = schema.json()["paths"]
        assert "/api/v1/cameras" in paths
        assert "/health" in paths
        # WebSocket endpoints are served but excluded from the OpenAPI schema.
        docs = client.get("/docs")
        assert docs.status_code == 200
