from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.errors import ConfigError

DEFAULT_LOCK_PATH = Path(__file__).resolve().parent.parent / "model.lock"
_CHUNK_SIZE = 1 << 20


def sha256_file(path: Path, *, chunk_size: int = _CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ModelLock:
    repo: str
    revision: str
    files: Mapping[str, str]

    @classmethod
    def load(cls, path: Path | str | None = None) -> ModelLock:
        lock_path = Path(path) if path is not None else DEFAULT_LOCK_PATH
        try:
            raw = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
        except OSError as error:
            raise ConfigError(f"{lock_path}: {error}") from error
        except yaml.YAMLError as error:
            raise ConfigError(f"{lock_path}: не разбирается как YAML: {error}") from error
        return cls.from_mapping(raw, source=str(lock_path))

    @classmethod
    def from_mapping(cls, raw: Any, *, source: str = "model.lock") -> ModelLock:
        if not isinstance(raw, dict):
            raise ConfigError(f"{source}: expected fields repo/revision/files")
        repo = str(raw.get("repo") or "").strip()
        revision = str(raw.get("revision") or "").strip()
        files = raw.get("files")
        if not repo or not revision:
            raise ConfigError(f"{source}: need repo & revision")
        if not isinstance(files, dict) or not files:
            raise ConfigError(f"{source}: files cannot be empty")

        checksums: dict[str, str] = {}
        for name, digest in files.items():
            value = str(digest).strip().lower()
            if len(value) != 64 or not all(ch in "0123456789abcdef" for ch in value):
                raise ConfigError(f"{source}: {name}: expected sha256, got {digest!r}")
            checksums[str(name)] = value
        return cls(repo=repo, revision=revision, files=checksums)

    def url(self, filename: str) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{filename}"

    def expected(self, filename: str) -> str | None:
        return self.files.get(filename)

    def verify(self, directory: Path | str) -> list[str]:
        root = Path(directory)
        problems: list[str] = []
        for name, expected in sorted(self.files.items()):
            file = root / name
            if not file.is_file():
                problems.append(f"{name}: файла нет")
                continue
            actual = sha256_file(file)
            if actual != expected:
                problems.append(f"{name}: sha256 {actual}, expected {expected}")
        return problems

    def to_yaml(self) -> str:
        lines = [
            f"repo: {self.repo}",
            f"revision: {self.revision}",
            "",
            "files:",
        ]
        lines.extend(f"  {name}: {self.files[name]}" for name in sorted(self.files))
        return "\n".join(lines) + "\n"


def diff_files(
    current: Mapping[str, str],
    target: Mapping[str, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    changed = tuple(
        sorted(
            name for name, digest in current.items() if name in target and target[name] != digest
        )
    )
    missing = tuple(sorted(name for name in current if name not in target))
    return changed, missing

