import hashlib
import logging

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    Filter,
    HasIdCondition,
    PointStruct,
    VectorParams,
)

from src.config import settings

logger = logging.getLogger(__name__)


class QdrantManager:
    def __init__(self) -> None:
        self._client: AsyncQdrantClient | None = None

    async def connect(self) -> None:
        self._client = AsyncQdrantClient(
            host=settings.qdrant_host, port=settings.qdrant_port
        )
        logger.info("Connected to Qdrant at %s:%s", settings.qdrant_host, settings.qdrant_port)

    async def disconnect(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None

    async def _ensure_collection(self, vector_size: int) -> None:
        collections = {c.name for c in (await self._client.get_collections()).collections}
        if settings.qdrant_collection not in collections:
            await self._client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(
                    size=vector_size, distance=Distance.MANHATTAN
                ),
            )
            logger.info("Created Qdrant collection %s (dim=%d)", settings.qdrant_collection, vector_size)

    async def upsert_embedding(self, user_id: str, vector: list[float], payload: dict) -> None:
        await self._ensure_collection(len(vector))
        await self._client.upsert(
            collection_name=settings.qdrant_collection,
            points=[
                PointStruct(
                    id=self._user_id_to_int(user_id),
                    vector=vector,
                    payload={"user_id": user_id, **payload},
                )
            ],
        )

    async def get_vector(self, user_id: str) -> list[float] | None:
        points = await self._client.retrieve(
            collection_name=settings.qdrant_collection,
            ids=[self._user_id_to_int(user_id)],
            with_vectors=True,
        )
        if not points:
            return None
        return points[0].vector

    async def get_payload(self, user_id: str) -> dict | None:
        points = await self._client.retrieve(
            collection_name=settings.qdrant_collection,
            ids=[self._user_id_to_int(user_id)],
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None
        return points[0].payload

    async def search_nearest(
        self,
        source_party_rk: str,
        filtered_party_rks: list[str],
        top_k: int = 10,
    ) -> list[dict]:
        source_vector = await self.get_vector(source_party_rk)
        if source_vector is None:
            return []

        filtered_ids = [self._user_id_to_int(pk) for pk in filtered_party_rks]

        results = await self._client.query_points(
            collection_name=settings.qdrant_collection,
            query=source_vector,
            query_filter=Filter(
                must=[HasIdCondition(has_id=filtered_ids)],
            ),
            limit=top_k,
            with_payload=True,
        )

        return [
            {"party_rk": point.payload["user_id"], "distance": point.score}
            for point in results.points
        ]

    @staticmethod
    def _user_id_to_int(user_id: str) -> int:
        return int.from_bytes(
            hashlib.sha256(user_id.encode()).digest()[:8],
            byteorder="big",
        )


qdrant_manager = QdrantManager()
