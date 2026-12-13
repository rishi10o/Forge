from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import health, jobs, metrics
from app.db import engine
from app.queue import JobQueue


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.queue = JobQueue.from_url()
    try:
        yield
    finally:
        app.state.queue.close()
        engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title="Forge - Distributed Job Platform", lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(metrics.router)
    app.include_router(jobs.router)
    return app


app = create_app()
