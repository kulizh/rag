from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Settings
from src.errors import ConfigError, UnknownProject
from src.projects import ProjectSpec, Registry, resolve_one


def write_project(directory: Path, name: str, text: str) -> None:
    (directory / f"{name}.yaml").write_text(text, encoding="utf-8")


@pytest.fixture()
def projects_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "projects"
    directory.mkdir()
    write_project(
        directory,
        "example",
        """
        name: Пример
        sitemap: sitemap/example.xml
        collection: site
        skip_patterns:
          - /private/*
        """,
    )
    write_project(
        directory,
        "other",
        """
        sitemap: https://other.example/sitemap.xml
        """,
    )
    return directory


def test_load_reads_all_projects(projects_dir: Path) -> None:
    registry = Registry.load(projects_dir)
    assert registry.keys() == ["example", "other"]
    assert len(registry) == 2


def test_key_comes_from_file_name(projects_dir: Path) -> None:
    registry = Registry.load(projects_dir)
    assert registry.get("example").title == "Пример"
    assert registry.get("other").title == "other"


def test_unknown_project_raises(projects_dir: Path) -> None:
    registry = Registry.load(projects_dir)
    with pytest.raises(UnknownProject):
        registry.get("nope")


def test_enabled_filter(projects_dir: Path) -> None:
    write_project(projects_dir, "off", "sitemap: https://off.example/sitemap.xml\nenabled: false\n")
    registry = Registry.load(projects_dir)
    assert [spec.key for spec in registry.enabled()] == ["example", "other"]
    assert "off" in registry


def test_key_must_match_file_name(tmp_path: Path) -> None:
    directory = tmp_path / "projects"
    directory.mkdir()
    write_project(directory, "a", "key: b\nsitemap: https://a.example/sitemap.xml\n")
    with pytest.raises(ConfigError):
        Registry.load(directory)


def test_bad_key_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "projects"
    directory.mkdir()
    write_project(directory, "Bad Key", "sitemap: https://a.example/sitemap.xml\n")
    with pytest.raises(ConfigError):
        Registry.load(directory)


def test_add_pages_are_read(tmp_path: Path) -> None:
    directory = tmp_path / "projects"
    directory.mkdir()
    write_project(
        directory,
        "site",
        """
        sitemap: https://site.example/sitemap.xml
        add_pages:
          - https://site.example/about/
          - https://site.example/o-kompanii/
        """,
    )
    registry = Registry.load(directory)
    spec = registry.get("site")
    assert spec.add_pages == (
        "https://site.example/about/",
        "https://site.example/o-kompanii/",
    )
    settings = spec.settings(Settings())
    assert settings.add_pages == spec.add_pages


def test_missing_sitemap_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "projects"
    directory.mkdir()
    write_project(directory, "a", "name: без sitemap\n")
    with pytest.raises(ConfigError):
        Registry.load(directory)


def test_broken_yaml_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "projects"
    directory.mkdir()
    write_project(directory, "a", "sitemap: [не закрыт\n")
    with pytest.raises(ConfigError):
        Registry.load(directory)


def test_empty_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        Registry.load(tmp_path)


def test_settings_use_project_overrides(projects_dir: Path) -> None:
    base = Settings.from_env({"STATE_DIR": "/data/state", "COLLECTION_PREFIX": "site"})
    spec = Registry.load(projects_dir).get("example")
    settings = spec.settings(base)

    assert settings.collection == "site"  # явное переопределение из yaml
    assert settings.project_key == "example"
    assert settings.sitemap_url == "sitemap/example.xml"
    assert settings.skip_patterns == ("/private/*",)
    assert settings.state_db == Path("/data/state/example.db")


def test_collection_defaults_to_prefix_plus_key(projects_dir: Path) -> None:
    base = Settings.from_env({})
    spec = Registry.load(projects_dir).get("other")
    assert spec.settings(base).collection == "site_other"


def test_skip_patterns_default_to_empty(projects_dir: Path) -> None:
    base = Settings.from_env({})
    spec = Registry.load(projects_dir).get("other")
    assert spec.settings(base).skip_patterns == ()


def test_project_chunk_override_is_validated(tmp_path: Path) -> None:
    spec = ProjectSpec(key="a", sitemap="https://a.example/sitemap.xml", chunk_chars=100)
    base = Settings.from_env({})  # overlap по умолчанию 150 > 100
    with pytest.raises(ConfigError):
        spec.settings(base)


def test_resolve_one_with_single_project(tmp_path: Path) -> None:
    directory = tmp_path / "projects"
    directory.mkdir()
    write_project(directory, "only", "sitemap: https://only.example/sitemap.xml\n")
    registry = Registry.load(directory)
    assert resolve_one(registry, None).key == "only"


def test_resolve_one_requires_key_when_several(projects_dir: Path) -> None:
    registry = Registry.load(projects_dir)
    with pytest.raises(UnknownProject):
        resolve_one(registry, None)
    assert resolve_one(registry, "other").key == "other"
