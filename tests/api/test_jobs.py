"""The HTTP contract.

The interesting assertions are the status codes, because they are what a client
automates against: 201 vs 200 for a retried submission, 422 for something that will
never work, 429 for something worth retrying later.
"""

from uuid import uuid4

import pytest
from httpx import AsyncClient

from app.config import settings

ECHO = {"job_type": "echo", "payload": {"message": "hello"}}


async def test_submitting_a_job_returns_201_and_the_stored_row(client: AsyncClient) -> None:
    response = await client.post("/jobs", json=ECHO)

    assert response.status_code == 201
    body = response.json()
    assert body["job_type"] == "echo"
    assert body["status"] == "pending"
    assert body["payload"] == {"message": "hello"}
    assert body["result"] is None
    assert body["attempts"] == 0
    assert body["last_error"] is None
    assert uuid4() != body["id"]


async def test_the_response_never_exposes_the_claim_token(client: AsyncClient) -> None:
    response = await client.post("/jobs", json=ECHO)

    # The token authorises a completion write. Handing it to clients would defeat
    # the fencing guard entirely.
    assert "claim_token" not in response.json()
    assert "locked_by" not in response.json()


async def test_the_payload_may_be_omitted(client: AsyncClient) -> None:
    response = await client.post("/jobs", json={"job_type": "echo"})

    assert response.status_code == 201
    assert response.json()["payload"] == {}


async def test_an_unknown_job_type_is_rejected_with_the_known_ones(
    client: AsyncClient,
) -> None:
    response = await client.post("/jobs", json={"job_type": "does-not-exist", "payload": {}})

    # 422, not 500: the request is understood and will never succeed, so retrying is
    # pointless and the client needs to know why.
    assert response.status_code == 422
    assert "echo" in response.json()["detail"]


async def test_a_missing_job_type_is_rejected_by_validation(client: AsyncClient) -> None:
    response = await client.post("/jobs", json={"payload": {}})

    assert response.status_code == 422


async def test_an_empty_job_type_is_rejected_by_validation(client: AsyncClient) -> None:
    response = await client.post("/jobs", json={"job_type": "", "payload": {}})

    assert response.status_code == 422


async def test_a_retried_submission_returns_200_and_the_original_job(
    client: AsyncClient,
) -> None:
    body = {**ECHO, "idempotency_key": "invoice-91"}

    first = await client.post("/jobs", json=body)
    second = await client.post("/jobs", json=body)

    assert first.status_code == 201
    # A different code for the same key, so a client can tell "created" from
    # "already had this" without guessing.
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]


async def test_a_full_queue_answers_429_with_a_retry_hint(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MAX_QUEUE_DEPTH", 1)
    await client.post("/jobs", json=ECHO)

    response = await client.post("/jobs", json=ECHO)

    # 429 rather than 503: the service is healthy, this caller is early.
    assert response.status_code == 429
    assert response.headers["Retry-After"] == str(settings.RETRY_AFTER_SECONDS)


async def test_fetching_a_job_returns_it(client: AsyncClient) -> None:
    created = (await client.post("/jobs", json=ECHO)).json()

    response = await client.get(f"/jobs/{created['id']}")

    assert response.status_code == 200
    assert response.json()["id"] == created["id"]


async def test_fetching_an_unknown_job_returns_404(client: AsyncClient) -> None:
    response = await client.get(f"/jobs/{uuid4()}")

    assert response.status_code == 404


async def test_fetching_a_malformed_id_returns_422(client: AsyncClient) -> None:
    response = await client.get("/jobs/not-a-uuid")

    assert response.status_code == 422


async def test_listing_returns_the_newest_first(client: AsyncClient) -> None:
    ids = [(await client.post("/jobs", json=ECHO)).json()["id"] for _ in range(3)]

    response = await client.get("/jobs")

    assert response.status_code == 200
    assert [job["id"] for job in response.json()] == list(reversed(ids))


async def test_listing_respects_the_limit(client: AsyncClient) -> None:
    for _ in range(3):
        await client.post("/jobs", json=ECHO)

    response = await client.get("/jobs", params={"limit": 2})

    assert len(response.json()) == 2


@pytest.mark.parametrize("limit", [0, -1, 101])
async def test_an_out_of_range_limit_is_rejected(client: AsyncClient, limit: int) -> None:
    response = await client.get("/jobs", params={"limit": limit})

    # Bounded so a client cannot ask for the whole table in one request.
    assert response.status_code == 422
