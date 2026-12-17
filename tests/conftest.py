"""Fixtures for tests that run against a real Postgres and a real Redis.

Nothing here is mocked. The whole point of the suite is the behaviour of concurrent
`UPDATE` statements under `SKIP LOCKED` and the semantics of `now()` on one shared
clock, and a fake database would be asserting that my mock behaves like my mock.

By default the tests spin up throwaway containers. Point them at an already-running
pair instead with `--database-url` / `--redis-url`, which is quicker for the inner
loop and works without Docker.
"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

import pytest
from redis import Redis
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.orm import Session, sessionmaker

from app.db import Base
from app.models import Job  # noqa: F401  (registers the table on Base.metadata)
from app.queue import JobQueue

SessionFactory = Callable[[], Session]
ScopedSessions = Callable[[], AbstractContextManager[Session]]

_PG_IMAGE = "postgres:17-alpine"
_REDIS_IMAGE = "redis:8-alpine"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--database-url",
        default=None,
        help="Run against this Postgres instead of starting a container.",
    )
    parser.addoption(
        "--redis-url",
        default=None,
        help="Run against this Redis instead of starting a container.",
    )


@pytest.fixture(scope="session")
def database_url(request: pytest.FixtureRequest) -> Iterator[str]:
    provided = request.config.getoption("--database-url")
    if provided:
        url = str(provided)
        _ensure_database_exists(url)
        yield url
        return

    from testcontainers.postgres import PostgresContainer

    with PostgresContainer(_PG_IMAGE, driver="psycopg") as container:
        yield container.get_connection_url()


@pytest.fixture(scope="session")
def redis_url(request: pytest.FixtureRequest) -> Iterator[str]:
    provided = request.config.getoption("--redis-url")
    if provided:
        yield str(provided)
        return

    from testcontainers.redis import RedisContainer

    with RedisContainer(_REDIS_IMAGE) as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(container.port)
        yield f"redis://{host}:{port}/0"


def _ensure_database_exists(url: str) -> None:
    """Creates the target database if it is missing, connecting via `postgres`."""
    target = make_url(url)
    if target.database in (None, "postgres"):
        return

    admin = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": target.database},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{target.database}"'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def engine(database_url: str) -> Iterator[Engine]:
    # The suite opens several connections at once on purpose, to make workers race.
    engine = create_engine(database_url, future=True, pool_size=16, max_overflow=8)
    # create_all rather than `alembic upgrade head`: the tests are about runtime
    # behaviour, and the migrations are verified separately by `alembic check`,
    # which fails if they have drifted from these models.
    Base.metadata.create_all(bind=engine)
    yield engine
    engine.dispose()


@pytest.fixture
def sessions(engine: Engine) -> SessionFactory:
    return sessionmaker(bind=engine, autoflush=False)


@pytest.fixture
def scoped_sessions(sessions: SessionFactory) -> ScopedSessions:
    """`sessions` wrapped as a context manager, the shape the services take."""

    @contextmanager
    def factory() -> Iterator[Session]:
        db = sessions()
        try:
            yield db
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    return factory


@pytest.fixture
def db(sessions: SessionFactory) -> Iterator[Session]:
    session = sessions()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def clean_tables(engine: Engine) -> Iterator[None]:
    """Empties the table before each test so ordering cannot matter."""
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE jobs"))
    yield


@pytest.fixture
def queue(redis_url: str) -> Iterator[JobQueue]:
    client = Redis.from_url(redis_url, decode_responses=True)
    client.flushdb()
    transport = JobQueue(client, pending_key="test:queue")
    yield transport
    client.flushdb()
    transport.close()
