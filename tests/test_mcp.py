from __future__ import annotations

import pytest

from src.domain import Chunk, ScoredChunk
from src.errors import CollectionNotReady, UnknownProject
from src.mcp_server import BASE_INSTRUCTIONS, MIN_SCORE, tool_search


class FakeBackend:
    def __init__(
        self, *, points: int = 454, broken: bool = False, score: float = 0.81234
    ) -> None:
        self._points = points
        self._broken = broken
        self._score = score

    @property
    def collection(self) -> str:
        return "site_example"

    def count_points(self) -> int:
        if self._broken:
            raise ConnectionError("qdrant недоступен")
        return self._points

    def search(self, query: str, *, limit: int = 5, per_url: int = 2) -> list[ScoredChunk]:
        if self._broken:
            raise CollectionNotReady("коллекция не построена")
        return [
            ScoredChunk(
                chunk=Chunk(
                    url="https://site.example/buy/", title="Рассрочка", text="т" * 2000
                ),
                score=self._score,
            )
        ]


def test_search_returns_compact_results() -> None:
    result = tool_search({"example": FakeBackend()}, "example", "рассрочка", chars=50)
    assert result["project"] == "example"
    assert result["query"] == "рассрочка"
    assert "hint" not in result
    hit = result["results"][0]
    assert hit["score"] == 0.8123
    assert hit["url"] == "https://site.example/buy/"
    assert len(hit["text"]) == 51  # 50 символов плюс многоточие


def test_search_default_chars_is_800() -> None:
    """Модели нужен более длинный фрагмент, чем виджету."""
    result = tool_search({"example": FakeBackend()}, "example", "рассрочка")
    assert len(result["results"][0]["text"]) == 801


def test_search_drops_irrelevant_hits_and_adds_hint() -> None:
    result = tool_search({"example": FakeBackend(score=0.31)}, "example", "аккредитив")
    assert result["results"] == []
    assert "на сайте этого нет" in result["hint"]
    assert "0.310" in result["hint"]


def test_search_keeps_hits_above_threshold() -> None:
    result = tool_search(
        {"example": FakeBackend(score=MIN_SCORE + 0.01)}, "example", "рассрочка"
    )
    assert len(result["results"]) == 1
    assert "результаты слабые" in result["hint"]


def test_search_has_no_hint_for_good_hits() -> None:
    result = tool_search({"example": FakeBackend()}, "example", "рассрочка")
    assert "hint" not in result


def test_search_hint_when_nothing_found_at_all() -> None:
    class EmptyBackend(FakeBackend):
        def search(self, query: str, *, limit: int = 5, per_url: int = 2) -> list[ScoredChunk]:
            return []

    result = tool_search({"example": EmptyBackend()}, "example", "что-то")
    assert result["results"] == []
    assert "0.000" in result["hint"]


def test_search_unknown_project() -> None:
    with pytest.raises(UnknownProject):
        tool_search({"example": FakeBackend()}, "other", "рассрочка")


def test_search_validates_limits() -> None:
    backends = {"example": FakeBackend()}
    with pytest.raises(ValueError):
        tool_search(backends, "example", "рассрочка", limit=0)
    with pytest.raises(ValueError):
        tool_search(backends, "example", "рассрочка", limit=51)
    with pytest.raises(ValueError):
        tool_search(backends, "example", "рассрочка", per_url=21)
    with pytest.raises(ValueError):
        tool_search(backends, "example", "рассрочка", min_score=1.5)


def test_search_propagates_missing_collection() -> None:
    with pytest.raises(CollectionNotReady):
        tool_search({"step": FakeBackend(broken=True)}, "step", "рассрочка")


def test_instructions_do_not_list_projects() -> None:
    """Клиент видит только правила: какие проекты есть — наружу не уходит."""
    assert "example" not in BASE_INSTRUCTIONS
    assert "Проекты, по которым есть индекс" not in BASE_INSTRUCTIONS
    assert "передаёт вызывающая система" in BASE_INSTRUCTIONS


def test_instructions_keep_rules() -> None:
    assert "hint" in BASE_INSTRUCTIONS
    assert "url" in BASE_INSTRUCTIONS
    assert "score" in BASE_INSTRUCTIONS
