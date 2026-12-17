from __future__ import annotations

from pathlib import Path

import pytest

from src.errors import LockBusy
from src.locks import FileLock


def test_second_lock_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "locks" / "example.lock"
    with FileLock(path), pytest.raises(LockBusy):
        FileLock(path).acquire()


def test_lock_is_released(tmp_path: Path) -> None:
    path = tmp_path / "example.lock"
    with FileLock(path):
        pass
    with FileLock(path):
        pass


def test_lock_writes_pid(tmp_path: Path) -> None:
    path = tmp_path / "example.lock"
    with FileLock(path):
        assert path.read_text().strip().isdigit()
