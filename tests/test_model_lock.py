from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.errors import ConfigError
from src.model_lock import ModelLock, diff_files, sha256_file


def lock_raw() -> dict[str, object]:
    return {
        "repo": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "files": {"weights.bin": "a" * 64},
    }


def test_from_mapping_reads_fields() -> None:
    lock = ModelLock.from_mapping(lock_raw())
    assert lock.repo == "BAAI/bge-m3"
    assert lock.revision.startswith("5617a9f")
    assert lock.expected("weights.bin") == "a" * 64


def test_url_pins_revision() -> None:
    lock = ModelLock.from_mapping(lock_raw())
    assert lock.url("weights.bin") == (
        "https://huggingface.co/BAAI/bge-m3/resolve/"
        "5617a9f61b028005a4858fdac845db406aefb181/weights.bin"
    )


def test_missing_repo_is_rejected() -> None:
    raw = lock_raw()
    raw["repo"] = ""
    with pytest.raises(ConfigError):
        ModelLock.from_mapping(raw)


def test_bad_checksum_is_rejected() -> None:
    raw = lock_raw()
    raw["files"] = {"weights.bin": "не sha256"}
    with pytest.raises(ConfigError):
        ModelLock.from_mapping(raw)


def test_empty_files_is_rejected() -> None:
    raw = lock_raw()
    raw["files"] = {}
    with pytest.raises(ConfigError):
        ModelLock.from_mapping(raw)


def test_verify_passes_on_matching_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"hello")
    (tmp_path / "b.txt").write_bytes(b"world")
    raw = {
        "repo": "BAAI/bge-m3",
        "revision": "main",
        "files": {
            "a.txt": sha256_file(tmp_path / "a.txt"),
            "b.txt": sha256_file(tmp_path / "b.txt"),
        },
    }
    assert ModelLock.from_mapping(raw).verify(tmp_path) == []


def test_verify_reports_missing_and_changed(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"hello")
    raw = {
        "repo": "BAAI/bge-m3",
        "revision": "main",
        "files": {"a.txt": "b" * 64, "b.txt": "c" * 64},
    }
    problems = ModelLock.from_mapping(raw).verify(tmp_path)
    assert len(problems) == 2
    assert any("a.txt" in problem for problem in problems)
    assert any("b.txt" in problem and "файла нет" in problem for problem in problems)


def test_repo_lock_file_is_valid() -> None:
    """Настоящий model.lock из репозитория читается и содержит веса."""
    lock = ModelLock.load()
    assert lock.repo == "BAAI/bge-m3"
    assert len(lock.files) >= 5
    assert lock.expected("pytorch_model.bin")


def test_to_yaml_roundtrip() -> None:
    lock = ModelLock.from_mapping(lock_raw())
    text = lock.to_yaml()
    assert "revision: 5617a9f" in text
    assert "files:" in text
    assert ModelLock.from_mapping(yaml.safe_load(text)) == lock


def test_to_yaml_sorts_files() -> None:
    lock = ModelLock.from_mapping(
        {
            "repo": "BAAI/bge-m3",
            "revision": "main",
            "files": {"b.txt": "b" * 64, "a.txt": "a" * 64},
        }
    )
    body = [line for line in lock.to_yaml().splitlines() if line.startswith("  ")]
    assert body == [f"  a.txt: {'a' * 64}", f"  b.txt: {'b' * 64}"]


def test_diff_files_reports_changed_and_missing() -> None:
    current = {"a": "1" * 64, "b": "2" * 64, "c": "3" * 64}
    target = {"a": "1" * 64, "b": "9" * 64}
    changed, missing = diff_files(current, target)
    assert changed == ("b",)
    assert missing == ("c",)


def test_diff_files_without_changes() -> None:
    current = {"a": "1" * 64}
    assert diff_files(current, dict(current)) == ((), ())


def test_diff_files_ignores_new_upstream_files() -> None:
    """Появившийся на HF файл не попадает в lock сам по себе."""
    current = {"a": "1" * 64}
    changed, missing = diff_files(current, {"a": "1" * 64, "model.safetensors": "2" * 64})
    assert changed == ()
    assert missing == ()
