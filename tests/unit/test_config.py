"""Unit tests: configuration loading, layering and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.core.config import load_settings
from app.core.exceptions import ConfigError
from tests.conftest import make_test_settings


def test_loads_development_environment() -> None:
    settings = load_settings("development")
    assert settings.app.environment == "development"
    assert settings.logging.level == "DEBUG"


def test_production_layers_override_defaults() -> None:
    settings = load_settings("production")
    assert settings.logging.json_logs is True
    assert settings.server.cors_origins == []
    # Values kept from default.yaml
    assert settings.detection.image_size == 640


def test_explicit_overrides_win(tmp_path: Path) -> None:
    settings = load_settings(
        "development",
        overrides={
            "detection": {"confidence": 0.75},
            "storage": {"data_dir": str(tmp_path)},
        },
    )
    assert settings.detection.confidence == 0.75
    assert settings.storage.data_dir == str(tmp_path)


def test_env_var_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMANSENSE_DETECTION__CONFIDENCE", "0.9")
    settings = load_settings("development", overrides={"detection": {"confidence": 0.4}})
    assert settings.detection.confidence == 0.9  # env > yaml


def test_env_var_json_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMANSENSE_SERVER__CORS_ORIGINS", '["http://x.example"]')
    settings = load_settings("development")
    assert settings.server.cors_origins == ["http://x.example"]


def test_invalid_confidence_rejected() -> None:
    with pytest.raises(ConfigError) as excinfo:
        make_test_settings(detection={"confidence": 5.0})
    assert "validation failed" in str(excinfo.value)


def test_invalid_database_url_rejected() -> None:
    with pytest.raises(ConfigError):
        make_test_settings(database={"url": "mysql://nope"})


def test_invalid_log_level_rejected() -> None:
    with pytest.raises(ConfigError):
        make_test_settings(logging={"level": "LOUD"})


def test_crowd_levels_must_be_monotonic() -> None:
    with pytest.raises(ConfigError):
        make_test_settings(crowd={"density_levels": {"low": 9, "medium": 3, "high": 15}})


def test_zone_polygon_needs_three_points() -> None:
    with pytest.raises(ConfigError):
        make_test_settings(
            crowd={
                "density_levels": {"low": 1, "medium": 2, "high": 3},
                "zones": [{"id": "z", "polygon": [[0, 0], [1, 1]]}],
            }
        )


def test_missing_default_yaml(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings("development", config_dir=tmp_path / "does_not_exist")


def test_fully_validated_settings_fixture(test_settings) -> None:
    assert test_settings.database.url.startswith("sqlite:///")
    assert test_settings.processing.snapshot_dir != "snapshots"  # tmp-isolated
    zone_ids = [z.id for z in test_settings.crowd.zones]
    assert "left_half" in zone_ids


def test_env_environment_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMANSENSE_ENV", "production")
    settings = load_settings()
    assert settings.app.environment == "production"
