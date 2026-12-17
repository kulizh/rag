from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.answers import Answer
from src.api import create_app
from src.domain import Chunk, ScoredChunk
from src.errors import CollectionNotReady


class FakeBackend:
    def __init__(self, *, points: int = 454, broken: bool = False) -> None:
        self._points = points
        self._broken = broken

    @property
    def collection(self) -> str:
        return "site_example"

    def count_points(self) -> int:
        if self._broken:
            raise ConnectionError("qdrant недоступен")
        return self._points

    def search(self, query: str, *, limit: int = 5, per_url: int = 2) -> list[ScoredChunk]:
        if self._broken:
            raise CollectionNotReady("коллекция site_example не найдена")
        return [
            ScoredChunk(
                chunk=Chunk(url="https://site.example/complex/", title="ЖК", text="т" * 1000),
                score=0.8123,
            )
        ]


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(create_app(backends={"example": FakeBackend()})) as test_client:
        yield test_client


def test_healthz_returns_counters_without_project_names(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "projects": 1, "points": 454}
    # имена проектов и коллекций наружу не уходят
    assert "example" not in response.text
    assert "site" not in response.text.replace("status", "")


def test_healthz_is_degraded_when_one_project_fails() -> None:
    backends = {"a": FakeBackend(), "b": FakeBackend(broken=True)}
    with TestClient(create_app(backends=backends)) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "projects": 2, "points": 454}


def test_healthz_returns_503_when_all_projects_fail() -> None:
    backends = {"broken": FakeBackend(broken=True)}
    with TestClient(create_app(backends=backends)) as client:
        response = client.get("/healthz")
    assert response.status_code == 503
    assert response.json() == {"status": "error", "projects": 1, "points": 0}


def test_project_healthz(client: TestClient) -> None:
    response = client.get("/v1/example/healthz")
    assert response.status_code == 200
    assert response.json()["points"] == 454


def test_project_healthz_returns_503_when_broken() -> None:
    backends = {"example": FakeBackend(broken=True)}
    with TestClient(create_app(backends=backends)) as client:
        response = client.get("/v1/example/healthz")
    assert response.status_code == 503


def test_search_returns_hits_without_long_text(client: TestClient) -> None:
    response = client.get(
        "/v1/example/search", params={"q": "рассрочка", "chars": 50}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["project"] == "example"
    assert body["query"] == "рассрочка"
    assert body["took_ms"] >= 0
    hit = body["results"][0]
    assert hit["score"] == 0.8123
    assert hit["url"] == "https://site.example/complex/"
    assert len(hit["text"]) == 51  # 50 символов плюс многоточие


def test_search_validates_query(client: TestClient) -> None:
    assert client.get("/v1/example/search").status_code == 422
    assert client.get("/v1/example/search", params={"q": "x" * 513}).status_code == 422


def test_search_unknown_project_returns_404(client: TestClient) -> None:
    response = client.get("/v1/nope/search", params={"q": "рассрочка"})
    assert response.status_code == 404
    assert "nope" in response.json()["detail"]


def test_search_returns_503_without_collection() -> None:
    backends = {"example": FakeBackend(broken=True)}
    with TestClient(create_app(backends=backends)) as client:
        response = client.get("/v1/example/search", params={"q": "рассрочка"})
    assert response.status_code == 503
    assert "site_example" in response.json()["detail"]


def test_openapi_and_docs_are_disabled(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_search_returns_answer_when_backend_supports_it() -> None:
    class AnswerBackend(FakeBackend):
        def answer(self, query, hits):
            return Answer(
                text="Застройщику уже 19 лет.",
                title="О компании",
                url="https://site.example/company/",
                score=0.8,
            )

    backends = {"example": AnswerBackend()}
    with TestClient(create_app(backends=backends)) as test_client:
        data = test_client.get(
            "/v1/example/search", params={"q": "сколько лет застройщику"}
        ).json()
    assert data["answer"]["text"] == "Застройщику уже 19 лет."
    assert data["answer"]["url"] == "https://site.example/company/"
