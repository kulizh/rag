from __future__ import annotations

import logging

from src.config import Settings
from src.embeddings import EmbedderPool
from src.errors import AiRagError
from src.projects import Registry
from src.search import SearchBackend, Searcher
from src.sparse import get_sparse_embedder
from src.store import VectorStore, create_client

LOGGER = logging.getLogger(__name__)


def build_backends(settings: Settings, registry: Registry) -> dict[str, SearchBackend]:
    client = create_client(settings.qdrant_url)
    pool = EmbedderPool()
    backends: dict[str, SearchBackend] = {}

    for spec in registry.enabled():
        try:
            project_settings = spec.settings(settings)
        except AiRagError:
            LOGGER.exception("project error: %s, skip", spec.key)
            continue
        backends[spec.key] = Searcher(
            embedder=pool.get(project_settings),
            store=VectorStore.from_settings(project_settings, client=client),
            sparse=get_sparse_embedder(project_settings.sparse_model),
            answer_sentences=project_settings.answer_sentences,
        )
        LOGGER.info(
            "project %s: collection %s, model %s",
            spec.key,
            project_settings.collection,
            project_settings.model_name,
        )

    if not backends:
        LOGGER.warning("no projects in registry")
    return backends
