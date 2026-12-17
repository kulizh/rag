from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from pathlib import Path

from src.config import Settings

LOGGER = logging.getLogger(__name__)

class Embedder:
    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        max_seq_length: int = 512,
        batch_size: int = 16,
        torch_threads: int = 0,
    ) -> None:
        if not model_name:
            raise ValueError("model name not set")
        if batch_size <= 0:
            raise ValueError("batch_size should be >0")

        # Путь должен быть абсолютным, иначе ищется на хаггинг-фейс
        local_path = Path(model_name)
        if local_path.is_dir():
            model_name = str(local_path.resolve())

        if torch_threads > 0:
            import torch

            torch.set_num_threads(torch_threads)

        from sentence_transformers import SentenceTransformer

        LOGGER.info("loading %s (device=%s)", model_name, device)
        self._model = SentenceTransformer(model_name, device=device)
        self._model.max_seq_length = max_seq_length
        self._batch_size = batch_size

        self._lock = threading.Lock()
        
        # Префиксы нужны только e5 (не bge-m3)
        needs_prefix = "e5" in model_name.lower()
        self._passage_prefix = "passage: " if needs_prefix else ""
        self._query_prefix = "query: " if needs_prefix else ""

    @classmethod
    def from_settings(cls, settings: Settings) -> Embedder:
        return cls(
            settings.model_name,
            device=settings.device,
            max_seq_length=settings.max_seq_length,
            batch_size=settings.batch_size,
            torch_threads=settings.torch_threads,
        )

    def encode_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = [self._passage_prefix + text for text in texts]
        with self._lock:
            vectors = self._model.encode(
                prepared,
                normalize_embeddings=True,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
        return [list(map(float, vector)) for vector in vectors]

    def encode_query(self, text: str) -> list[float]:
        with self._lock:
            vector = self._model.encode(
                [self._query_prefix + text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
        return [float(value) for value in vector]


class EmbedderPool:
    def __init__(self) -> None:
        self._models: dict[tuple[str, str, int, int, int], Embedder] = {}
        self._lock = threading.Lock()

    def get(self, settings: Settings) -> Embedder:
        key = (
            settings.model_name,
            settings.device,
            settings.max_seq_length,
            settings.batch_size,
            settings.torch_threads,
        )
        with self._lock:
            embedder = self._models.get(key)
            if embedder is None:
                embedder = Embedder.from_settings(settings)
                self._models[key] = embedder
            return embedder

    @property
    def loaded(self) -> int:
        return len(self._models)
