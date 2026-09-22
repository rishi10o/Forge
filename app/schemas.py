from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.models import JobStatus


class JobCreate(BaseModel):
    job_type: str = Field(min_length=1, max_length=64)
    payload: dict[str, Any] = Field(default_factory=dict)
    # Supplying a key makes the submission idempotent: a retried POST returns the
    # original job instead of queueing the work a second time.
    idempotency_key: str | None = Field(default=None, max_length=255)


class JobResponse(BaseModel):
    # populate from ORM model attributes, not just dicts
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    job_type: str
    status: JobStatus
    payload: dict[str, Any]
    result: dict[str, Any] | None = None
    attempts: int
    last_error: str | None = None
    created_at: datetime
    updated_at: datetime


# Deliberately not exposed: locked_by, locked_at and claim_token. They are internal
# coordination state, and the token in particular is what authorises a completion
# write, and handing it to clients would defeat the fencing guard.
