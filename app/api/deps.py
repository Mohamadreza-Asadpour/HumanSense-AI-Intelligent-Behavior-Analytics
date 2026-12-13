"""FastAPI dependencies pulling shared services from app.state.

Works for both HTTP requests (Request) and WebSocket sessions, where the
``app`` object itself is passed instead of a request.
"""

from __future__ import annotations

from typing import Any

from fastapi import Request, WebSocket

from app.core.config import AppConfig
from app.database.repositories.analytics_repository import Repositories
from app.events.event_bus import EventBus
from app.processing.manager import ProcessingManager


def _app(request: Request | WebSocket | Any) -> Any:
    """Return the FastAPI app from a request/websocket/app-like object."""
    return request.app if hasattr(request, "app") else request


def get_settings(request) -> AppConfig:
    return _app(request).state.settings


def get_repositories(request) -> Repositories:
    return _app(request).state.repositories


def get_manager(request) -> ProcessingManager:
    return _app(request).state.manager


def get_bus(request) -> EventBus:
    return _app(request).state.bus


def get_app_state(request) -> Any:
    return _app(request).state
