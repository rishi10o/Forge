from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST

from app import metrics

router = APIRouter(tags=["observability"])


@router.get("/metrics", include_in_schema=False)
def scrape() -> Response:
    """The Prometheus scrape endpoint.

    Excluded from the OpenAPI schema: it is not part of the job API, and its content
    type is Prometheus' text exposition format rather than JSON.
    """
    return Response(
        content=metrics.generate_latest(metrics.registry()),
        media_type=CONTENT_TYPE_LATEST,
    )
