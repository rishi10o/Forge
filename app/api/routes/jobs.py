from uuid import UUID

from fastapi import APIRouter, HTTPException, Response, status

from app.api.deps import DbSession, Limit, Queue
from app.config import settings
from app.handlers import InvalidPayloadError, UnknownJobTypeError, registered_types
from app.schemas import JobCreate, JobResponse
from app.services import submission

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
def create_job(body: JobCreate, db: DbSession, queue: Queue, response: Response) -> JobResponse:
    try:
        accepted = submission.submit(db, queue, request=body)
    except UnknownJobTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"unknown job_type {exc.job_type!r}; known types: {registered_types()}",
        ) from exc
    except InvalidPayloadError as exc:
        # The payload can never work for this type, so this is the same class of
        # answer as a schema violation, not a failure worth queueing and retrying.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"invalid payload for job_type {body.job_type!r}: {exc}",
        ) from exc
    except submission.QueueFullError as exc:
        # Shedding beats accepting work the pool cannot reach: a queue that grows
        # without bound turns a throughput problem into unbounded latency for every
        # job already in it. Retry-After tells the client when it is worth trying.
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="queue is full",
            headers={"Retry-After": str(settings.RETRY_AFTER_SECONDS)},
        ) from exc

    if accepted.duplicate:
        response.status_code = status.HTTP_200_OK
    return JobResponse.model_validate(accepted.job)


@router.get("/{job_id}", response_model=JobResponse)
def get_job(job_id: UUID, db: DbSession) -> JobResponse:
    job = submission.fetch(db, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found")
    return JobResponse.model_validate(job)


@router.get("", response_model=list[JobResponse])
def list_jobs(db: DbSession, limit: Limit = 20) -> list[JobResponse]:
    jobs = submission.fetch_recent(db, limit=limit)
    return [JobResponse.model_validate(job) for job in jobs]
