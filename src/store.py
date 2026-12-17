from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.config import Settings
from src.domain import Chunk, ScoredChunk
from src.errors import CollectionNotReady

if TYPE_CHECKING:
    from qdrant_client import QdrantClient, models

LOGGER = logging.getLogger(__name__)

UPSERT_BATCH = 64
PAYLOAD_INDEXES = ("url", "type")
SPARSE_NAME = "bm25"
DEFAULT_VECTOR = ""


def create_client(url: str, *, timeout: float = 60.0) -> QdrantClient:
    from qdrant_client import QdrantClient

    return QdrantClient(url=url, timeout=timeout)


class VectorStore:
    def __init__(
        self,
        url: str,
        collection: str,
        vector_size: int,
        *,
        timeout: float = 60.0,
        client: QdrantClient | None = None,
    ) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size should be >0")
        if not collection:
            raise ValueError("name not set")

        self._client = client or create_client(url, timeout=timeout)
        self._collection = collection
        self._vector_size = vector_size

    @classmethod
    def from_settings(
        cls, settings: Settings, *, client: QdrantClient | None = None
    ) -> VectorStore:
        return cls(
            settings.qdrant_url,
            settings.collection,
            settings.vector_size,
            client=client,
        )

    @property
    def collection(self) -> str:
        return self._collection

    def collection_exists(self) -> bool:
        return bool(self._client.collection_exists(self._collection))

    def require_collection(self) -> None:
        if not self.collection_exists():
            raise CollectionNotReady(
                f"collection {self._collection} not found (indexator.py)"
            )

    def ensure_collection(self) -> bool:
        from qdrant_client import models

        created = False
        if not self.collection_exists():
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=self._vector_size,
                    distance=models.Distance.COSINE,
                ),
                sparse_vectors_config={
                    SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            created = True
            LOGGER.info(
                "collection built %s (%d)", self._collection, self._vector_size
            )
        else:
            self._ensure_sparse_config()

        self._ensure_payload_indexes()
        return created

    def _ensure_sparse_config(self) -> None:
        from qdrant_client import models

        info = self._client.get_collection(self._collection)
        existing = getattr(info.config.params, "sparse_vectors", None) or {}
        if SPARSE_NAME in existing:
            return
        self._client.create_vector_name(
            self._collection,
            SPARSE_NAME,
            models.SparseVectorNameConfig(
                sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF)
            ),
        )
        LOGGER.info("sparse vector %s added to %s", SPARSE_NAME, self._collection)

    def _ensure_payload_indexes(self) -> None:
        from qdrant_client import models

        info = self._client.get_collection(self._collection)
        existing = set(getattr(info, "payload_schema", None) or ())
        for field in PAYLOAD_INDEXES:
            if field in existing:
                continue
            self._client.create_payload_index(
                self._collection, field, models.PayloadSchemaType.KEYWORD
            )

    def count(self) -> int:
        return int(self._client.count(self._collection).count)

    def delete_url(self, url: str) -> None:
        from qdrant_client import models

        self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="url", match=models.MatchValue(value=url))]
                )
            ),
        )

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        sparse: Sequence[models.SparseVector] | None = None,
    ) -> None:
        from qdrant_client import models

        if len(chunks) != len(vectors):
            raise ValueError("chunks != vectors")
        if sparse is not None and len(sparse) != len(vectors):
            raise ValueError("chunks != sparse")

        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            payload = {
                "url": chunk.url,
                "title": chunk.title,
                "text": chunk.text,
                "type": chunk.kind,
            }
            if chunk.question:
                payload["question"] = chunk.question
            if sparse is None:
                value: object = list(vector)
            else:
                value = {DEFAULT_VECTOR: list(vector), SPARSE_NAME: sparse[index]}
            points.append(
                models.PointStruct(id=str(uuid.uuid4()), vector=value, payload=payload)
            )
        for start in range(0, len(points), UPSERT_BATCH):
            self._client.upsert(self._collection, points[start : start + UPSERT_BATCH])

    def search(
        self,
        vector: Sequence[float],
        *,
        limit: int,
        sparse: models.SparseVector | None = None,
    ) -> list[ScoredChunk]:
        if limit <= 0:
            return []

        if sparse is not None and len(sparse.indices):
            points = self._hybrid_points(vector, sparse, limit)
        else:
            points = self._dense_points(vector, limit)

        results: list[ScoredChunk] = []
        for point in points:
            payload = point.payload or {}
            dense = self._dense_vector(point.vector)
            score = _cosine(vector, dense) if dense else float(point.score or 0.0)
            results.append(
                ScoredChunk(
                    chunk=Chunk(
                        url=str(payload.get("url") or ""),
                        title=str(payload.get("title") or ""),
                        text=str(payload.get("text") or ""),
                    ),
                    score=score,
                )
            )
        return results

    def _dense_points(self, vector: Sequence[float], limit: int):
        return self._client.query_points(
            self._collection,
            query=list(vector),
            limit=limit,
            with_payload=True,
            with_vectors=True,
        ).points

    def _hybrid_points(
        self, vector: Sequence[float], sparse: models.SparseVector, limit: int
    ):
        from qdrant_client import models

        return self._client.query_points(
            self._collection,
            prefetch=[
                models.Prefetch(query=list(vector), limit=limit),
                models.Prefetch(query=sparse, using=SPARSE_NAME, limit=limit),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            with_vectors=True,
        ).points

    @staticmethod
    def _dense_vector(vector) -> list[float]:
        if isinstance(vector, dict):
            value = vector.get(DEFAULT_VECTOR)
            if value is None and len(vector) == 1:
                value = next(iter(vector.values()))
            vector = value
        if vector is None:
            return []
        return [float(item) for item in vector]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0
