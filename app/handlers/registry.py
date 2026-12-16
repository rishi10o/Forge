from app.handlers.base import Handler, HandlerSpec, Validator

_SPECS: dict[str, HandlerSpec] = {}


class UnknownJobTypeError(LookupError):
    def __init__(self, job_type: str) -> None:
        super().__init__(f"no handler registered for job type {job_type!r}")
        self.job_type = job_type


def register(
    job_type: str,
    handler: Handler,
    *,
    batchable: bool = False,
    validate: Validator | None = None,
) -> None:
    if job_type in _SPECS:
        raise ValueError(f"job type {job_type!r} is already registered")
    _SPECS[job_type] = HandlerSpec(
        job_type=job_type,
        run=handler,
        batchable=batchable,
        validate=validate,
    )


def unregister(job_type: str) -> None:
    _SPECS.pop(job_type, None)


def get(job_type: str) -> HandlerSpec:
    spec = _SPECS.get(job_type)
    if spec is None:
        raise UnknownJobTypeError(job_type)
    return spec


def is_registered(job_type: str) -> bool:
    return job_type in _SPECS


def registered_types() -> tuple[str, ...]:
    return tuple(sorted(_SPECS))
