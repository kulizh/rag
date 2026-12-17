from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel

from src.config import Settings
from src.errors import AiRagError, CollectionNotReady
from src.projects import Registry
from src.runtime import build_backends
from src.search import SearchBackend
from src.text import snippet

LOGGER = logging.getLogger(__name__)

DEFAULT_CHARS = 400
MAX_QUERY_CHARS = 512


class Hit(BaseModel):
    score: float
    title: str
    url: str
    text: str


class AnswerHit(BaseModel):
    text: str
    title: str
    url: str
    score: float


class SearchResponse(BaseModel):
    project: str
    query: str
    took_ms: int
    answer: AnswerHit | None = None
    results: list[Hit]


class ProjectHealth(BaseModel):
    status: str
    collection: str
    points: int


class Health(BaseModel):
    status: str
    projects: int
    points: int


class ProjectInfo(BaseModel):
    key: str
    collection: str
    points: int | None


class ProjectsResponse(BaseModel):
    projects: list[ProjectInfo]


def create_app(backends: Mapping[str, SearchBackend] | None = None) -> FastAPI:
    @asynccontextmanager 
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if backends is not None:
            app.state.backends = dict(backends)
        else:
            app.state.backends = _build_backends()
        yield

    app = FastAPI(
        title="ai-rag",
        version="2.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    def backend_of(request: Request, project: str) -> SearchBackend:
        available: dict[str, SearchBackend] = request.app.state.backends
        backend = available.get(project)
        if backend is None:
            raise HTTPException(
                status_code=404, detail=f"project {project!r} not found"
            )
        return backend

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": "ai-rag",
        }

    @app.get("/healthz", response_model=Health)
    def healthz(request: Request, response: Response) -> Health:
        available: dict[str, SearchBackend] = request.app.state.backends
        reachable = 0
        points = 0

        for backend in available.values():
            try:
                points += backend.count_points()
            except Exception:  # noqa: BLE001 — healthz обязан отвечать, а не падать
                LOGGER.warning("healthz: project unavailable", exc_info=True)
                continue
            reachable += 1

        if not available or reachable == 0:
            response.status_code = 503
            status = "error"
        elif reachable < len(available):
            status = "degraded"
        else:
            status = "ok"
        return Health(status=status, projects=len(available), points=points)

    @app.get("/v1/{project}/healthz", response_model=ProjectHealth)
    def project_healthz(request: Request, project: str, response: Response) -> ProjectHealth:
        backend = backend_of(request, project)
        try:
            points = backend.count_points()
        except Exception: 
            LOGGER.warning("healthz: project unavailable", exc_info=True)
            response.status_code = 503
            return ProjectHealth(status="error", collection=backend.collection, points=0)
        return ProjectHealth(status="ok", collection=backend.collection, points=points)

    @app.get("/v1/{project}/search", response_model=SearchResponse)
    def search(
        request: Request,
        project: str,
        q: Annotated[
            str,
            Query(min_length=1, max_length=MAX_QUERY_CHARS),
        ],
        limit: Annotated[int, Query(ge=1, le=50)] = 5,
        per_url: Annotated[
            int,
            Query(ge=0, le=20),
        ] = 2,
        chars: Annotated[
            int, Query(ge=50, le=4000)
        ] = DEFAULT_CHARS,
    ) -> SearchResponse:
        backend = backend_of(request, project)
        started = time.perf_counter()
        try:
            hits = backend.search(q, limit=limit, per_url=per_url)
        except CollectionNotReady as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        took_ms = int((time.perf_counter() - started) * 1000)
        answer_fn = getattr(backend, "answer", None)
        answer = answer_fn(q, hits) if answer_fn else None

        return SearchResponse(
            project=project,
            query=q,
            took_ms=took_ms,
            answer=(
                AnswerHit(
                    text=answer.text,
                    title=answer.title,
                    url=answer.url,
                    score=round(answer.score, 4),
                )
                if answer
                else None
            ),
            results=[
                Hit(
                    score=round(hit.score, 4),
                    title=hit.chunk.title,
                    url=hit.chunk.url,
                    text=snippet(hit.chunk.text, q, chars),
                )
                for hit in hits
            ],
        )

    return app


def _build_backends() -> dict[str, SearchBackend]:
    settings = Settings.from_env()
    try:
        registry = Registry.load(settings.projects_dir)
    except AiRagError:
        LOGGER.exception("Could not read projects registry %s", settings.projects_dir)
        raise
    return build_backends(settings, registry)


app = create_app()
