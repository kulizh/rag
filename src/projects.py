"""Реестр проектов: какие сайты индексируются и как их искать.

Проекты описываются файлами ``projects/<key>.yaml`` в репозитории: добавление
нового сайта — это pull request с одним файлом, без правок кода и контейнеров.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from src.config import Settings
from src.errors import ConfigError, UnknownProject

LOGGER = logging.getLogger(__name__)

# Ключ попадает в URL (/v1/<key>/search) и в имя коллекции Qdrant.
KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SUFFIXES = (".yaml", ".yml")


@dataclass(frozen=True, slots=True)
class ProjectSpec:
    """Один проект: что индексировать и как это искать."""

    key: str
    sitemap: str
    name: str = ""
    collection: str | None = None
    skip_patterns: tuple[str, ...] | None = None
    add_pages: tuple[str, ...] = ()
    url_rewrite_from: str = ""
    url_rewrite_to: str = ""
    model_name: str | None = None
    chunk_chars: int | None = None
    chunk_overlap: int | None = None
    enabled: bool = True

    def __post_init__(self) -> None:
        if not KEY_RE.match(self.key):
            raise ConfigError(
                f"ключ проекта {self.key!r}: допустимы a-z, 0-9, '-', '_', до 64 символов"
            )
        if not self.sitemap:
            raise ConfigError(f"проект {self.key}: не задан sitemap")
        if self.chunk_chars is not None and self.chunk_chars <= 0:
            raise ConfigError(f"проект {self.key}: chunk_chars должен быть больше нуля")
        if self.chunk_overlap is not None and self.chunk_overlap < 0:
            raise ConfigError(f"проект {self.key}: chunk_overlap не может быть отрицательным")

    @property
    def title(self) -> str:
        return self.name or self.key

    def settings(self, base: Settings) -> Settings:
        """Настройки проекта: глобальные значения плюс переопределения из yaml."""
        return replace(
            base,
            project_key=self.key,
            collection=self.collection or f"{base.collection_prefix}_{self.key}",
            sitemap_url=self.sitemap,
            skip_patterns=self.skip_patterns if self.skip_patterns is not None else (),
            add_pages=self.add_pages,
            url_rewrite_from=self.url_rewrite_from,
            url_rewrite_to=self.url_rewrite_to,
            model_name=self.model_name or base.model_name,
            chunk_chars=self.chunk_chars if self.chunk_chars is not None else base.chunk_chars,
            chunk_overlap=(
                self.chunk_overlap if self.chunk_overlap is not None else base.chunk_overlap
            ),
            state_db=base.state_dir / f"{self.key}.db",
        )


class Registry:
    """Все проекты, загруженные из каталога ``projects/``."""

    def __init__(self, projects: Mapping[str, ProjectSpec]) -> None:
        self._projects = dict(projects)

    @classmethod
    def load(cls, directory: Path | str) -> Registry:
        path = Path(directory)
        if not path.is_dir():
            raise ConfigError(f"нет каталога проектов {path}")

        projects: dict[str, ProjectSpec] = {}
        for file in sorted(path.iterdir()):
            if not file.is_file() or file.suffix.lower() not in _SUFFIXES:
                continue
            spec = _load_file(file)
            if spec.key in projects:
                raise ConfigError(f"проект {spec.key} объявлен дважды")
            projects[spec.key] = spec
            LOGGER.debug("проект %s: %s", spec.key, spec.sitemap)

        if not projects:
            raise ConfigError(f"в {path} нет ни одного описания проекта (*.yaml)")
        return cls(projects)

    def __contains__(self, key: object) -> bool:
        return key in self._projects

    def __iter__(self) -> Iterator[ProjectSpec]:
        return iter(self.enabled())

    def __len__(self) -> int:
        return len(self._projects)

    def get(self, key: str) -> ProjectSpec:
        spec = self._projects.get(key)
        if spec is None:
            known = ", ".join(sorted(self._projects)) or "нет"
            raise UnknownProject(f"проект {key!r} не найден; в реестре: {known}")
        return spec

    def enabled(self) -> list[ProjectSpec]:
        return [spec for spec in self.specs() if spec.enabled]

    def specs(self) -> list[ProjectSpec]:
        return [spec for _, spec in sorted(self._projects.items())]

    def keys(self) -> list[str]:
        return sorted(self._projects)


def resolve_one(registry: Registry, key: str | None) -> ProjectSpec:
    """Проект для CLI: явный ключ или единственный включённый."""
    if key:
        return registry.get(key)
    enabled = registry.enabled()
    if len(enabled) == 1:
        return enabled[0]
    known = ", ".join(spec.key for spec in enabled) or "нет"
    raise UnknownProject(f"проект не указан, а в реестре их несколько: {known}")


def _load_file(path: Path) -> ProjectSpec:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise ConfigError(f"{path.name}: не разбирается как YAML: {error}") from error
    except OSError as error:
        raise ConfigError(f"{path.name}: {error}") from error

    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: ожидался набор полей вида 'sitemap: ...'")

    key = path.stem
    declared = raw.get("key")
    if declared and declared != key:
        raise ConfigError(f"{path.name}: key={declared!r} не совпадает с именем файла")

    return ProjectSpec(
        key=key,
        sitemap=str(raw.get("sitemap") or ""),
        name=str(raw.get("name") or ""),
        collection=_optional_str(raw.get("collection")),
        skip_patterns=_patterns(raw.get("skip_patterns"), path.name),
        add_pages=_patterns(raw.get("add_pages"), path.name) or (),
        url_rewrite_from=str(raw.get("url_rewrite_from") or ""),
        url_rewrite_to=str(raw.get("url_rewrite_to") or ""),
        model_name=_optional_str(raw.get("model_name")),
        chunk_chars=_optional_int(raw.get("chunk_chars"), path.name),
        chunk_overlap=_optional_int(raw.get("chunk_overlap"), path.name),
        enabled=bool(raw.get("enabled", True)),
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any, source: str) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"{source}: ожидалось целое число, получено {value!r}") from error


def _patterns(value: Any, source: str) -> tuple[str, ...] | None:
    """Список glob-шаблонов; строка тоже принимается (через запятую)."""
    if value is None:
        return None
    if isinstance(value, str):
        items: Sequence[str] = value.split(",")
    elif isinstance(value, list):
        items = [str(item) for item in value]
    else:
        raise ConfigError(f"{source}: skip_patterns должен быть списком или строкой")
    return tuple(item.strip() for item in items if item.strip())
