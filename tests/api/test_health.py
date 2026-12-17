"""Liveness and readiness.

The distinction is the point: liveness answers "is this process wedged, restart it",
readiness answers "should traffic come here". Conflating them makes an orchestrator
restart a healthy API because a dependency blipped.
"""

from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.api.deps import get_queue
from app.db import get_db


async def test_liveness_does_not_depend_on_anything_external(client: AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readiness_passes_when_both_dependencies_answer(client: AsyncClient) -> None:
    response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


async def test_readiness_fails_when_the_database_is_unreachable(
    app: FastAPI, client: AsyncClient
) -> None:
    class BrokenSession:
        def execute(self, *_: Any, **__: Any) -> Any:
            raise OSError("connection refused")

    app.dependency_overrides[get_db] = lambda: BrokenSession()

    response = await client.get("/readyz")

    # 503 so a load balancer takes this instance out rather than killing it: the
    # process is fine, its dependency is not.
    assert response.status_code == 503
    assert response.json()["detail"] == "database unreachable"


async def test_readiness_fails_when_redis_is_unreachable(app: FastAPI, client: AsyncClient) -> None:
    class BrokenQueue:
        def ping(self) -> bool:
            raise OSError("connection refused")

    app.dependency_overrides[get_queue] = lambda: BrokenQueue()

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["detail"] == "queue unreachable"


@pytest.mark.parametrize("path", ["/healthz", "/readyz"])
async def test_health_endpoints_need_no_body(client: AsyncClient, path: str) -> None:
    assert (await client.get(path)).status_code in (200, 503)
