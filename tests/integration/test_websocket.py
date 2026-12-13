"""Integration: WebSocket endpoints (events stream, live stream errors)."""

from __future__ import annotations

import pytest
from app.events.models import Event, EventType
from app.main import create_app
from fastapi.testclient import TestClient


@pytest.fixture()
def app_client(test_settings):
    app = create_app(settings=test_settings)
    with TestClient(app) as client:
        yield app, client


class TestEventsWebSocket:
    def test_connect_receives_publish(self, app_client) -> None:
        app, client = app_client
        with client.websocket_connect("/ws/events") as ws:
            event = Event(event_type=EventType.FALL_SUSPECTED, camera_id="cam_ws", track_id=7)
            app.state.bus.publish(event)
            found = False
            for _ in range(6):
                message = ws.receive_json()
                if message.get("event_id") == event.event_id:
                    found = True
                    break
            assert found
            assert message["event_type"] == "fall_suspected"
            assert message["severity"] == "medium"

    def test_new_subscriber_gets_recent_buffer(self, app_client) -> None:
        app, client = app_client
        app.state.bus.publish(Event(event_type=EventType.PERSON_DETECTED, camera_id="cam_hist", track_id=1))
        with client.websocket_connect("/ws/events") as ws:
            message = ws.receive_json()
            assert message["event_type"] == "person_detected"


class TestLiveWebSocket:
    def test_live_camera_not_running_yields_error_frame(self, app_client) -> None:
        app, client = app_client
        client.post("/api/v1/cameras", json={"id": "cam_off", "source": "0"})
        with client.websocket_connect("/ws/live?camera=cam_off") as ws:
            message = ws.receive_json()
            assert message["type"] == "error"
            assert "not running" in message["message"]

    def test_live_unknown_camera_yields_error_frame(self, app_client) -> None:
        _, client = app_client
        with client.websocket_connect("/ws/live?camera=ghost") as ws:
            message = ws.receive_json()
            assert message["type"] == "error"
