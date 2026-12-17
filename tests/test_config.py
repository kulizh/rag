from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Settings
from src.errors import ConfigError


def test_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.vector_size == 1024
    assert settings.chunk_chars == 1200
    assert settings.chunk_overlap == 150
    assert settings.collection_prefix == "site"
    assert settings.projects_dir == Path("projects")
    assert settings.state_dir == Path("state")


def test_reads_values_from_mapping() -> None:
    settings = Settings.from_env(
        {
            "VECTOR_SIZE": "768",
            "CHUNK_CHARS": "800",
            "CHUNK_OVERLAP": "100",
            "REQUEST_TIMEOUT": "12.5",
            "STATE_DIR": "/data/state",
            "PROJECTS_DIR": "/app/projects",
            "COLLECTION_PREFIX": "docs",
            "LOG_LEVEL": "DEBUG",
        }
    )
    assert settings.vector_size == 768
    assert settings.chunk_chars == 800
    assert settings.chunk_overlap == 100
    assert settings.request_timeout == 12.5
    assert settings.state_dir == Path("/data/state")
    assert settings.projects_dir == Path("/app/projects")
    assert settings.collection_prefix == "docs"
    assert settings.log_level == "DEBUG"


def test_invalid_int_raises_config_error() -> None:
    with pytest.raises(ConfigError):
        Settings.from_env({"VECTOR_SIZE": "много"})


def test_overlap_must_be_less_than_chunk() -> None:
    with pytest.raises(ConfigError):
        Settings.from_env({"CHUNK_CHARS": "100", "CHUNK_OVERLAP": "100"})


def test_collection_prefix_is_validated() -> None:
    with pytest.raises(ConfigError):
        Settings.from_env({"COLLECTION_PREFIX": "site имя"})


def test_settings_are_immutable() -> None:
    settings = Settings.from_env({})
    with pytest.raises(AttributeError):
        settings.chunk_chars = 10  # type: ignore[misc]
