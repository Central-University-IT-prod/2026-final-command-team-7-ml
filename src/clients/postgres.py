import logging

import asyncpg

from src.config import settings

logger = logging.getLogger(__name__)


class PostgresClient:
    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        self._pool = await asyncpg.create_pool(
            host=settings.pg_host,
            port=settings.pg_port,
            user=settings.pg_user,
            password=settings.pg_password,
            database=settings.pg_database,
            min_size=1,
            max_size=10,
            max_inactive_connection_lifetime=300.0
        )
        logger.info("Connected to PostgreSQL at %s:%s", settings.pg_host, settings.pg_port)

    async def disconnect(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    async def fetchone(self, query: str, *args) -> asyncpg.Record | None:
        try:
            async with self._pool.acquire() as conn:
                return await conn.fetchrow(query, *args)
        except (ConnectionRefusedError, OSError, asyncpg.InterfaceError):
            logger.warning("PostgreSQL connection dropped, reconnecting and retrying once")
            await self.disconnect()
            await self.connect()
            async with self._pool.acquire() as conn:
                return await conn.fetchrow(query, *args)


pg = PostgresClient()
