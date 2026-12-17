from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from urllib.parse import urlparse


def normalize_url(url: str, *, rewrite_from: str = "", rewrite_to: str = "") -> str:
    if rewrite_from and rewrite_from in url:
        return url.replace(rewrite_from, rewrite_to)
    return url


def is_skipped(url: str, patterns: Sequence[str]) -> bool:
    if " " in url:
        return True
    parsed = urlparse(url)
    if parsed.query:
        return True
    return any(fnmatch.fnmatch(parsed.path, pattern) for pattern in patterns)


def redirected_to_index(requested: str, final: str) -> bool:
    source, target = urlparse(requested), urlparse(final)
    return target.path in ("", "/") and source.path not in ("", "/")


def unique_urls(*groups: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for group in groups:
        for url in group:
            if url in seen:
                continue
            seen.add(url)
            merged.append(url)
    return merged
