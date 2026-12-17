from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.domain import ScoredChunk
from src.text import query_terms, sentence_score, sentences

DEFAULT_ANSWER_SENTENCES = 2
DEFAULT_ANSWER_CHARS = 400
DEFAULT_MIN_SCORE = 0.40
MAX_HITS = 10
MIN_SENTENCE_CHARS = 15


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    url: str
    title: str
    score: float


def make_answer(
    hits: Sequence[ScoredChunk],
    query: str,
    *,
    max_sentences: int = DEFAULT_ANSWER_SENTENCES,
    max_chars: int = DEFAULT_ANSWER_CHARS,
    min_score: float = DEFAULT_MIN_SCORE,
) -> Answer | None:
    terms = query_terms(query)
    if not terms or max_sentences <= 0:
        return None

    candidates: list[tuple[int, int, str, ScoredChunk]] = []
    for hit in hits[:MAX_HITS]:
        if hit.score < min_score:
            continue
        for index, sentence in enumerate(sentences(hit.chunk.text)):
            if len(sentence) < MIN_SENTENCE_CHARS:
                continue
            score = sentence_score(sentence, terms)
            if score <= 0:
                continue
            candidates.append((score, index, sentence, hit))
    if not candidates:
        return None

    candidates.sort(key=lambda item: (-item[0], len(item[2])))
    best_score, _, _, best_hit = candidates[0]
    chosen: list[tuple[int, str]] = []
    total = 0
    for score, index, sentence, hit in candidates:
        if hit is not best_hit or score < best_score:
            break
        if len(chosen) >= max_sentences:
            break
        if total + len(sentence) + 1 > max_chars:
            break
        chosen.append((index, sentence))
        total += len(sentence) + 1

    chosen.sort(key=lambda item: item[0])
    text = " ".join(sentence for _, sentence in chosen).strip()
    if not text:
        return None
    return Answer(
        text=text,
        url=best_hit.chunk.url,
        title=best_hit.chunk.title,
        score=best_hit.score,
    )
