from __future__ import annotations

from collections.abc import Sequence

from src.domain import QUESTION_TYPE, ScoredChunk


def pick_per_url(
    hits: Sequence[ScoredChunk],
    *,
    limit: int,
    per_url: int,
) -> list[ScoredChunk]:
    if limit <= 0:
        return []
    if per_url <= 0:
        return list(hits[:limit])

    picked: list[ScoredChunk] = []
    seen: dict[str, int] = {}
    seen_text: dict[tuple[str, str], str] = {}
    for hit in hits:
        url = hit.chunk.url
        key = (url, hit.chunk.text)
        previous = seen_text.get(key)
        if previous is not None and (
            previous == QUESTION_TYPE or hit.chunk.kind == QUESTION_TYPE
        ):
            continue
        seen_text[key] = hit.chunk.kind
        if seen.get(url, 0) >= per_url:
            continue
        seen[url] = seen.get(url, 0) + 1
        picked.append(hit)
        if len(picked) >= limit:
            break
    return picked
