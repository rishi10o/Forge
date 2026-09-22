from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Format: postgresql+psycopg://<user>:<password>@<host>:<port>/<dbname>
    DATABASE_URL: str = "postgresql+psycopg://postgres:dev@localhost:5432/forge"
    REDIS_URL: str = "redis://localhost:6379/0"

    # Wide enough that the pool is never the API's concurrency limit (see app/db.py),
    # with the steady-state set kept small so a scaled-out worker pool does not hold
    # dozens of idle connections open against Postgres.
    DB_POOL_SIZE: int = Field(default=5, ge=1)
    DB_MAX_OVERFLOW: int = Field(default=40, ge=0)
    DB_POOL_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0)

    QUEUE_KEY: str = "forge:queue:pending"

    MAX_ATTEMPTS: int = Field(default=3, ge=1)

    # A processing job whose lock is older than this is assumed lost and re-driven.
    # Must exceed the longest expected job duration: too short and healthy long jobs
    # get duplicated, too long and a crashed worker's job sits idle for that long.
    VISIBILITY_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0)

    # Backoff delay is BASE * 2**(attempts-1), clamped to MAX, then jittered.
    RETRY_BACKOFF_BASE_SECONDS: float = Field(default=2.0, gt=0)
    RETRY_BACKOFF_MAX_SECONDS: float = Field(default=300.0, gt=0)

    # A pending job older than this never reached a worker (its Redis signal was
    # lost), so the sweeper re-enqueues it. See app/services/recovery.py.
    PENDING_SWEEP_AFTER_SECONDS: float = Field(default=30.0, gt=0)
    RECOVERY_INTERVAL_SECONDS: float = Field(default=10.0, gt=0)
    RECOVERY_BATCH_SIZE: int = Field(default=100, ge=1)

    # Seconds a worker will wait on the queue before looping, so it can notice a
    # shutdown signal instead of blocking indefinitely.
    QUEUE_POP_TIMEOUT_SECONDS: int = Field(default=2, ge=1)
    SHUTDOWN_DRAIN_SECONDS: float = Field(default=30.0, gt=0)

    # Admission control: submissions are shed once the queue is this deep.
    MAX_QUEUE_DEPTH: int = Field(default=10_000, ge=1)
    RETRY_AFTER_SECONDS: int = Field(default=5, ge=1)

    # Batching policy: fire when either bound is reached, whichever comes first.
    MAX_BATCH_SIZE: int = Field(default=16, ge=1)
    MAX_WAIT_MS: int = Field(default=50, ge=0)

    CACHE_MAX_ENTRIES: int = Field(default=10_000, ge=0)

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Inference libraries default to an all-core thread pool. With N workers on one
    # box that oversubscribes the CPU and makes any scaling measurement meaningless,
    # so each worker is pinned to a fixed share. See RESULTS.md.
    INFERENCE_THREADS: int = Field(default=1, ge=1)

    WORKER_METRICS_PORT: int = Field(default=9100, ge=1)
    # Set only when the API runs several uvicorn workers in one container. See the
    # multiprocess note in app/metrics.py. Leaving it unset while scaling with
    # --workers makes every metric report a random fraction of the truth.
    PROMETHEUS_MULTIPROC_DIR: str | None = None
    LOG_LEVEL: str = "INFO"


settings = Settings()
