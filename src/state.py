from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

_SCHEMA = "CREATE TABLE IF NOT EXISTS pages(url TEXT PRIMARY KEY, final TEXT, h TEXT)"
_QUESTIONS = (
    "CREATE TABLE IF NOT EXISTS questions(url TEXT PRIMARY KEY, d TEXT, c TEXT, q TEXT)"
)


class PageState:
    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self._path)
        self._db.execute(_SCHEMA)
        self._db.execute(_QUESTIONS)
        self._db.commit()

    def digest(self, url: str) -> str | None:
        row = self._db.execute("SELECT h FROM pages WHERE url = ?", (url,)).fetchone()
        return row[0] if row else None

    def save(self, url: str, final_url: str, digest: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO pages(url, final, h) VALUES (?, ?, ?)",
            (url, final_url, digest),
        )
        self._db.commit()

    def touch(self, url: str, final_url: str) -> None:
        self._db.execute("UPDATE pages SET final = ? WHERE url = ?", (final_url, url))
        self._db.commit()

    def remove(self, url: str) -> None:
        self._db.execute("DELETE FROM pages WHERE url = ?", (url,))
        self._db.execute("DELETE FROM questions WHERE url = ?", (url,))
        self._db.commit()

    def questions(self, url: str) -> tuple[str, str, list[list[str]]] | None:
        row = self._db.execute(
            "SELECT d, c, q FROM questions WHERE url = ?", (url,)
        ).fetchone()
        if not row:
            return None
        try:
            items = json.loads(row[2])
        except ValueError:
            return None
        if not isinstance(items, list):
            return None
        return str(row[0]), str(row[1]), items

    def save_questions(
        self, url: str, digest: str, config: str, items: list[list[str]]
    ) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO questions(url, d, c, q) VALUES (?, ?, ?, ?)",
            (url, digest, config, json.dumps(items, ensure_ascii=False)),
        )
        self._db.commit()

    def entries(self) -> Iterator[tuple[str, str | None]]:
        yield from self._db.execute("SELECT url, final FROM pages").fetchall()

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> PageState:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
