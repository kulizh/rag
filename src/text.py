from __future__ import annotations

import re

_WHITESPACE_RE = re.compile(r"\s+")
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_WORD_RE = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")
# Не резать абзац в первой трети
_MIN_CUT_RATIO = 3


def hard_split(paragraph: str, max_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars должен быть больше нуля")

    parts: list[str] = []
    rest = paragraph.strip()
    while len(rest) > max_chars:
        cut = rest.rfind(". ", 0, max_chars)
        if cut < max_chars // _MIN_CUT_RATIO:
            cut = rest.rfind(" ", 0, max_chars)
        if cut < max_chars // _MIN_CUT_RATIO:
            cut = max_chars
        else:
            # Точку оставляем в конце куска, а не в начале следующего.
            cut += 1
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        parts.append(rest)
    return parts


def chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars should be >0")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap: [0, max_chars)")

    units: list[str] = []
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        pieces = hard_split(paragraph, max_chars) if len(paragraph) > max_chars else [paragraph]
        units.extend(pieces)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > max_chars:
            chunks.append(current.strip())
            budget = min(overlap, max(0, max_chars - len(unit) - 1))
            tail = current[-budget:] if budget else ""
            current = f"{tail}\n{unit}" if tail else unit
        else:
            current = f"{current}\n{unit}" if current else unit
    if current.strip():
        chunks.append(current.strip())
    return chunks


def compact(text: str | None, limit: int) -> str:
    if limit <= 0:
        return ""
    flat = _WHITESPACE_RE.sub(" ", text or "").strip()
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def snippet(text: str | None, query: str, limit: int) -> str:
    if limit <= 0:
        return ""
    flat = _WHITESPACE_RE.sub(" ", text or "").strip()
    if len(flat) <= limit:
        return flat

    terms = {word.lower() for word in _WORD_RE.findall(query) if len(word) >= 3}
    if not terms:
        return compact(flat, limit)

    lowered = flat.lower()
    step = max(1, limit // 4)
    best_start = 0
    best_score = -1
    for start in range(0, len(flat) - limit + 1, step):
        window = lowered[start : start + limit]
        score = sum(window.count(term) for term in terms)
        if score > best_score:
            best_score = score
            best_start = start

    start = best_start
    if start > 0:
        cut = flat.rfind(". ", max(0, start - 100), start)
        if cut != -1:
            start = cut + 2
    end = start + limit
    fragment = flat[start:end].strip()
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(flat) else ""
    return f"{prefix}{fragment}{suffix}"


def clean_query(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    return "".join(ch for ch in text if ch == " " or ch.isprintable()).strip()


def query_terms(text: str | None) -> set[str]:
    return {word.lower() for word in _WORD_RE.findall(text or "") if len(word) >= 3}


def sentences(text: str | None) -> list[str]:
    flat = _WHITESPACE_RE.sub(" ", text or "").strip()
    if not flat:
        return []
    return [part.strip() for part in _SENTENCE_RE.split(flat) if part.strip()]


def sentence_score(sentence: str, terms: set[str]) -> int:
    if not terms:
        return 0
    words = {word.lower() for word in _WORD_RE.findall(sentence)}
    return len(words & terms)


def extract_title(html: str) -> str:
    match = _TITLE_RE.search(html)
    if not match:
        return ""
    return _WHITESPACE_RE.sub(" ", match.group(1)).strip()
