from collections.abc import AsyncIterator, Iterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.orm import Session

from app.api.deps import get_queue
from app.db import get_db
from app.main import create_app
from app.queue import JobQueue
from tests.conftest import SessionFactory


@pytest.fixture
def app(sessions: SessionFactory, queue: JobQueue) -> FastAPI:
    """The real app, with its two external dependencies pointed at the test ones.

    Overriding at the dependency boundary rather than patching module globals is the
    point of having them injected: the routes and services under test are untouched.
    """
    app = create_app()

    def override_db() -> Iterator[Session]:
        db = sessions()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_queue] = lambda: queue
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://forge.test") as client:
        yield client
