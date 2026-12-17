from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qdrant_client import models

LOGGER = logging.getLogger(__name__)

DEFAULT_SPARSE_MODEL = "Qdrant/bm25"


class SparseEmbedder:
    def __init__(self, model_name: str = DEFAULT_SPARSE_MODEL) -> None:
        if not model_name:
            raise ValueError("sparse model name not set")
        self._model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import SparseTextEmbedding

                    LOGGER.info("loading sparse model %s", self._model_name)
                    self._model = SparseTextEmbedding(model_name=self._model_name)
        return self._model

    @staticmethod
    def _to_vector(embedding) -> models.SparseVector:
        from qdrant_client import models

        return models.SparseVector(
            indices=[int(index) for index in embedding.indices],
            values=[float(value) for value in embedding.values],
        )

    def encode_passages(self, texts: Sequence[str]) -> list[models.SparseVector]:
        if not texts:
            return []
        model = self._ensure()
        return [self._to_vector(item) for item in model.embed(list(texts))]

    def encode_query(self, text: str) -> models.SparseVector:
        model = self._ensure()
        embed = getattr(model, "query_embed", None) or model.embed
        return self._to_vector(next(iter(embed([text]))))


_instance: SparseEmbedder | None = None
_instance_lock = threading.Lock()


def get_sparse_embedder(model_name: str = DEFAULT_SPARSE_MODEL) -> SparseEmbedder:
    global _instance
    if _instance is None or _instance.model_name != model_name:
        with _instance_lock:
            if _instance is None or _instance.model_name != model_name:
                _instance = SparseEmbedder(model_name)
    return _instance
