from httpx import AsyncClient
from prometheus_client import CONTENT_TYPE_LATEST


async def test_the_scrape_endpoint_serves_the_exposition_format(client: AsyncClient) -> None:
    response = await client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"] == CONTENT_TYPE_LATEST


async def test_a_submission_shows_up_in_the_scrape(client: AsyncClient) -> None:
    await client.post("/jobs", json={"job_type": "echo", "payload": {}})

    body = (await client.get("/metrics")).text

    assert 'forge_jobs_submitted_total{job_type="echo"}' in body


async def test_a_rejection_is_counted_separately_from_a_submission(
    client: AsyncClient,
) -> None:
    await client.post("/jobs", json={"job_type": "nope", "payload": {}})

    body = (await client.get("/metrics")).text

    # A refused request is not throughput. Counting it as one would make an overload
    # look like a healthy, busy system.
    assert 'forge_jobs_rejected_total{reason="unknown_type"}' in body


async def test_the_scrape_endpoint_stays_out_of_the_public_schema(
    client: AsyncClient,
) -> None:
    schema = (await client.get("/openapi.json")).json()

    assert "/metrics" not in schema["paths"]
    assert "/jobs" in schema["paths"]
