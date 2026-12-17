from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from collections.abc import Iterator

import requests

from src.errors import SitemapError
from src.urls import normalize_url

LOGGER = logging.getLogger(__name__)

_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"


class SitemapReader:
    def __init__(
        self,
        session: requests.Session,
        *,
        timeout: float = 30.0,
        rewrite_from: str = "",
        rewrite_to: str = "",
    ) -> None:
        self._session = session
        self._timeout = timeout
        self._rewrite_from = rewrite_from
        self._rewrite_to = rewrite_to

    def urls(self, source: str) -> Iterator[str]:
        yield from self._walk(source, set())

    def _walk(self, source: str, seen: set[str]) -> Iterator[str]:
        if source in seen:
            return
        seen.add(source)

        root = self._parse(self._read(source))
        is_index = root.tag == _NS + "sitemapindex"

        for loc in root.iter(_NS + "loc"):
            child = (loc.text or "").strip()
            if not child:
                continue
            if is_index:
                yield from self._walk(self._resolve(source, child), seen)
            else:
                yield normalize_url(
                    child, rewrite_from=self._rewrite_from, rewrite_to=self._rewrite_to
                )

    def _read(self, source: str) -> bytes:
        if source.startswith(("http://", "https://")):
            response = self._session.get(source, timeout=self._timeout)
            response.raise_for_status()
            return response.content
        try:
            with open(source, "rb") as handle:
                return handle.read()
        except OSError as error:
            raise SitemapError(f"{source}: {error}") from error

    @staticmethod
    def _parse(content: bytes) -> ET.Element:
        try:
            return ET.fromstring(content)
        except ET.ParseError:
            # Иногда файл приходит с BOM — пробуем ещё раз после чистки.
            try:
                return ET.fromstring(content.decode("utf-8-sig").strip())
            except (ET.ParseError, UnicodeDecodeError) as error:
                raise SitemapError(f"sitemap not readable: {error}") from error

    @staticmethod
    def _resolve(source: str, child: str) -> str:
        if child.startswith(("http://", "https://")) or os.path.isabs(child):
            return child
        return os.path.join(os.path.dirname(source), child)
