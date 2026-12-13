from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text

from app.api.deps import DbSession, Queue

router = APIRouter(tags=["health"])


@router.get("/healthz")
def liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
def readiness(db: DbSession, queue: Queue) -> dict[str, str]:
    """Separate from liveness so an orchestrator restarts a wedged process but only
    stops routing traffic to one that has merely lost a dependency."""
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="database unreachable"
        ) from exc

    try:
        queue.ping()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="queue unreachable"
        ) from exc

    return {"status": "ready"}
