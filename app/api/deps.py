from typing import Annotated

from fastapi import Depends, Query, Request
from sqlalchemy.orm import Session

from app.db import get_db
from app.queue import JobQueue


def get_queue(request: Request) -> JobQueue:
    """The Redis client is owned by the app lifespan, not created per request.

    Its connection pool is the thing worth sharing; building one per request would
    open and tear down a socket for a single LPUSH.
    """
    queue: JobQueue = request.app.state.queue
    return queue


DbSession = Annotated[Session, Depends(get_db)]
Queue = Annotated[JobQueue, Depends(get_queue)]
Limit = Annotated[int, Query(ge=1, le=100)]
