from __future__ import annotations

from src.domain import QUESTION_TYPE, Chunk, ScoredChunk
from src.ranking import pick_per_url


def hit(url: str, score: float) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(url=url, title="t", text="x"), score=score)


def test_pick_per_url_limits_chunks_from_one_page() -> None:
    hits = [hit("a", 0.9), hit("a", 0.8), hit("a", 0.7), hit("b", 0.6)]
    picked = pick_per_url(hits, limit=3, per_url=2)
    assert [item.chunk.url for item in picked] == ["a", "a", "b"]


def test_pick_per_url_without_limit_returns_best_n() -> None:
    hits = [hit("a", 0.9), hit("a", 0.8), hit("b", 0.7)]
    picked = pick_per_url(hits, limit=2, per_url=0)
    assert len(picked) == 2
    assert picked[1].chunk.url == "a"


def test_pick_per_url_respects_limit() -> None:
    hits = [hit(str(index), 1.0 - index / 10) for index in range(10)]
    assert len(pick_per_url(hits, limit=4, per_url=1)) == 4


def test_pick_per_url_handles_empty_and_zero_limit() -> None:
    assert pick_per_url([], limit=5, per_url=1) == []
    assert pick_per_url([hit("a", 0.5)], limit=0, per_url=1) == []


def test_pick_per_url_drops_question_duplicate_of_chunk() -> None:
    page = ScoredChunk(chunk=Chunk(url="a", title="t", text="текст"), score=0.9)
    question = ScoredChunk(
        chunk=Chunk(
            url="a", title="t", text="текст", question="что это", kind=QUESTION_TYPE
        ),
        score=0.8,
    )
    picked = pick_per_url([page, question], limit=5, per_url=2)
    assert [item.score for item in picked] == [0.9]
