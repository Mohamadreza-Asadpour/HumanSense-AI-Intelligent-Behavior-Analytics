"""Database engine and session management."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import AppConfig
from app.core.exceptions import DatabaseError
from app.core.logging import get_logger

logger = get_logger("database")


class Database:
    """Engine + session factory for the configured database URL."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._url = config.database.url
        try:
            if self._url.startswith("sqlite://"):
                self._engine = create_engine(
                    self._url,
                    echo=config.database.echo,
                    connect_args={"check_same_thread": False},
                )
            else:
                self._engine = create_engine(
                    self._url,
                    echo=config.database.echo,
                    pool_pre_ping=config.database.pool_pre_ping,
                )
        except Exception as exc:
            raise DatabaseError(f"Cannot create database engine: {exc}") from exc
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)
        self._lock = threading.Lock()

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def url(self) -> str:
        # Never leak credentials in logs/API: mask the password segment.
        url = self._url
        if "://" in url and "@" in url:
            scheme, rest = url.split("://", 1)
            if "@" in rest:
                host = rest.split("@", 1)[1]
                return f"{scheme}://***@{host}"
        return url

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Provide a transactional session scope."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def create_all(self) -> None:
        """Create tables directly (development shortcut).

        Production deployments should run Alembic migrations instead
        (``alembic upgrade head``); this method is idempotent either way.
        """
        from app.database.models import Base

        with self._lock:
            Base.metadata.create_all(self._engine)
            logger.info("Database schema ensured at %s", self.url)

    def health_check(self) -> bool:
        try:
            with self._engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception:
            logger.exception("Database health check failed")
            return False

    def dispose(self) -> None:
        self._engine.dispose()
