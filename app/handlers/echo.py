from app.handlers.base import HandlerRequest, JobResult, per_item
from app.handlers.registry import register


@per_item
def echo(request: HandlerRequest) -> JobResult:
    return {"echo": dict(request.payload)}


register("echo", echo)
