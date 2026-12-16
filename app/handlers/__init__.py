"""Job handlers, registered by importing them.

Adding a job type is one module here plus its register() call, and one line below.
Nothing in the API, the transport or the worker loop changes.
"""

from app.handlers import echo as echo  # noqa: F401
from app.handlers import infer as infer  # noqa: F401
from app.handlers import sleep as sleep  # noqa: F401
from app.handlers.base import (
    Handler,
    HandlerError,
    HandlerRequest,
    HandlerSpec,
    InvalidPayloadError,
    JobResult,
    PermanentError,
    Validator,
)
from app.handlers.registry import (
    UnknownJobTypeError,
    get,
    is_registered,
    register,
    registered_types,
    unregister,
)

__all__ = [
    "Handler",
    "HandlerError",
    "HandlerRequest",
    "HandlerSpec",
    "InvalidPayloadError",
    "JobResult",
    "PermanentError",
    "UnknownJobTypeError",
    "Validator",
    "get",
    "is_registered",
    "register",
    "registered_types",
    "unregister",
]
