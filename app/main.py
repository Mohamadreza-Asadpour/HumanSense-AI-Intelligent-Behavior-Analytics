"""FastAPI application factory for HumanSense AI."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import (
    analytics,
    cameras,
    detection,
    events,
    system,
    videos,
)
from app.api.websocket import routes as ws_routes
from app.core.config import AppConfig, ensure_runtime_dirs, load_settings
from app.core.exceptions import HumanSenseError
from app.core.logging import setup_logging
from app.database.repositories.analytics_repository import Repositories
from app.database.session import Database
from app.events.event_bus import EventBus
from app.processing.manager import ProcessingManager

logger = logging.getLogger("humansense.app")

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app(
    settings: AppConfig | None = None,
    env: str | None = None,
    config_dir: str | Path = "config",
) -> FastAPI:
    """Build the FastAPI application.

    ``settings`` is injectable for tests; when omitted, configuration is
    loaded and validated from ``config/`` + environment variables (startup
    fails fast on invalid configuration).
    """
    if settings is None:
        settings = load_settings(env=env, config_dir=config_dir)

    setup_logging(
        level=settings.logging.level,
        json_logs=settings.logging.json_logs,
        log_dir=settings.logging.log_dir,
        rotating_file=settings.logging.rotating_file,
        max_bytes=settings.logging.max_bytes,
        backup_count=settings.logging.backup_count,
    )
    ensure_runtime_dirs(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings)
        db.create_all()  # idempotent; Alembic remains the migration path
        repositories = Repositories(db)
        bus = EventBus(max_buffer=settings.events.in_memory_buffer)
        manager = ProcessingManager(settings, repositories, bus)
        app.state.settings = settings
        app.state.db = db
        app.state.repositories = repositories
        app.state.bus = bus
        app.state.manager = manager
        app.state.started_at = time.time()
        logger.info(
            "HumanSense AI %s started (env=%s, db=%s)",
            __version__,
            settings.app.environment,
            db.url,
        )
        yield
        logger.info("Shutting down: stopping processors and disposing DB...")
        manager.shutdown()
        db.dispose()

    app = FastAPI(
        title="HumanSense AI",
        description=(
            "Advanced human behavior analysis & intelligent video analytics "
            "platform. Detection, multi-person tracking, pose estimation, "
            "activity recognition, fall detection, anomaly screening and "
            "crowd analytics.\n\n"
            "**Ethics note:** anomaly scores are statistical screening "
            "signals, not judgments about individuals. No facial recognition "
            "or identity tracking is performed."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    origins = settings.server.cors_origins
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(HumanSenseError)
    async def humansense_error_handler(_: Request, exc: HumanSenseError) -> JSONResponse:
        logger.warning("API error %s: %s", exc.code, exc.message)
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(system.router)
    app.include_router(cameras.router)
    app.include_router(videos.router)
    app.include_router(detection.router)
    app.include_router(analytics.router)
    app.include_router(events.router)
    app.include_router(ws_routes.router)

    if FRONTEND_DIST.exists():
        app.mount(
            "/",
            StaticFiles(directory=str(FRONTEND_DIST), html=True),
            name="frontend",
        )
    else:

        @app.get("/", include_in_schema=False)
        async def root() -> dict:
            return {
                "name": "HumanSense AI",
                "version": __version__,
                "docs": "/docs",
                "note": "frontend/dist not built — API-only mode",
            }

    return app


def main() -> None:
    """Entry point: ``python -m app.main`` (dev server)."""
    import uvicorn

    settings = load_settings()
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.logging.level.lower(),
    )


if __name__ == "__main__":
    main()
