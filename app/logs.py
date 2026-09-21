import logging

from app.config import settings

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s %(message)s"


def configure(level: str | None = None) -> None:
    logging.basicConfig(level=level or settings.LOG_LEVEL, format=_FORMAT, force=True)
