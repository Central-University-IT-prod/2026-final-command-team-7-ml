import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.router import router
from src.clients.postgres import pg
from src.clients.qdrant import qdrant_manager
from src.clients.llm import llm_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("ML-service is starting...")
    await pg.connect()
    await qdrant_manager.connect()
    await llm_client.connect()
    yield
    await llm_client.disconnect()
    await pg.disconnect()
    await qdrant_manager.disconnect()
    logger.info("ML-service is shutting down...")


app = FastAPI(
    title="ML-service",
    lifespan=lifespan,
    docs_url="/docs",
    openapi_url="/openapi.json",
    root_path="/ml"
)

app.include_router(router)


@app.get("/ready")
async def ready():
    return {"status": "ok"}
