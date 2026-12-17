from __future__ import annotations

import logging

import requests

# Обрезает лишнее
import trafilatura

from src.domain import FetchedPage
from src.errors import FetchError
from src.text import extract_title

LOGGER = logging.getLogger(__name__)


def build_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    return session


class PageFetcher:
    def __init__(self, session: requests.Session, *, timeout: float = 30.0) -> None:
        self._session = session
        self._timeout = timeout

    def fetch(self, url: str) -> FetchedPage:
        try:
            response = self._session.get(url, timeout=self._timeout)
        except requests.RequestException as error:
            raise FetchError(f"сеть: {error}") from error

        if not response.encoding or response.encoding.lower() == "iso-8859-1":
            response.encoding = response.apparent_encoding or "utf-8"

        if response.status_code != 200:
            raise FetchError(f"HTTP {response.status_code}")

        return FetchedPage(url=url, final_url=response.url or url, html=response.text)


def extract_content(html: str) -> tuple[str | None, str]:
    text = trafilatura.extract(
        html,
        include_tables=True,
        include_comments=False,
        include_links=False,
    )
    title = extract_title(html)
    if not title:
        meta = trafilatura.extract_metadata(html)
        title = (meta.title if meta and meta.title else "") or ""
    return text, title
