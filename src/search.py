from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from src.answers import DEFAULT_ANSWER_SENTENCES, Answer, make_answer
from src.config import Settings
from src.domain import ScoredChunk
from src.embeddings import Embedder
from src.ranking import pick_per_url
from src.sparse import SparseEmbedder, get_sparse_embedder
from src.store import VectorStore
from src.text import clean_query

LOGGER = logging.getLogger(__name__)


class SearchBackend(Protocol):
    @property
    def collection(self) -> str: ...

    def count_points(self) -> int: ...

    def search(self, query: str, *, limit: int, per_url: int) -> list[ScoredChunk]: ...


class Searcher:
    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        sparse: SparseEmbedder | None = None,
        answer_sentences: int = DEFAULT_ANSWER_SENTENCES,
        oversample: int = 5,
    ) -> None:
        if oversample < 1:
            raise ValueError("oversample should be >0")
        self._embedder = embedder
        self._store = store
        self._sparse = sparse
        self._answer_sentences = answer_sentences
        self._oversample = oversample

    @classmethod
    def from_settings(cls, settings: Settings) -> Searcher:
        return cls(
            embedder=Embedder.from_settings(settings),
            store=VectorStore.from_settings(settings),
            sparse=get_sparse_embedder(settings.sparse_model),
            answer_sentences=settings.answer_sentences,
        )

    @property
    def collection(self) -> str:
        return self._store.collection

    def count_points(self) -> int:
        return self._store.count()

    def search(self, query: str, *, limit: int = 5, per_url: int = 2) -> list[ScoredChunk]:
        if limit <= 0:
            raise ValueError("limit should be >0")

        cleaned = clean_query(query)
        if not cleaned:
            raise ValueError("empty query")

        self._store.require_collection()
        vector = self._embedder.encode_query(cleaned)
        sparse = self._sparse.encode_query(cleaned) if self._sparse else None

        hits = self._store.search(vector, limit=limit * self._oversample, sparse=sparse)
        return pick_per_url(hits, limit=limit, per_url=per_url)

    def answer(self, query: str, hits: Sequence[ScoredChunk]) -> Answer | None:
        return make_answer(hits, query, max_sentences=self._answer_sentences)
