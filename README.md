# Forge: a batching inference server with durable execution

Accept requests over an API, persist them durably, and have a pool of workers
claim and execute them, with atomic claiming, retries, visibility timeouts, and
horizontal scaling. On top of that pipeline sits a serving layer that batches
requests into a locally-run model.

> Status: **complete and measured.** Durable core (atomic claiming, retries with
> backoff, visibility timeout, idempotency, fencing, graceful shutdown), a batching
> serving layer, and an observability stack, with an integration suite against a
> real Postgres and Redis.
>
> Measured in [`RESULTS.md`](RESULTS.md): **7.83× throughput from 8× the workers**
> (98% efficiency); **zero jobs lost when a worker is `SIGKILL`ed mid-execution**,
> recovered by the visibility timeout; **5× throughput from batching**; **64% lower
> median latency** from the result cache; and graceful `429` shedding at 2×
> overload with every accepted job still completed.

## Architecture (target)

```
POST /jobs ──▶ FastAPI ──▶ PostgreSQL (source of truth: job state)
                  │
                  └──▶ Redis (signal) ──▶ Worker pool ──▶ Batcher ──▶ local
                                          (atomic claim)   (size +   CPU model
                                                            wait ms)
                  Prometheus + Grafana ◀── metrics
```

- **FastAPI**: accepts requests, returns an id instantly; sheds load when full.
- **PostgreSQL**: source of truth; a request is durable before it is acknowledged.
- **Redis**: fast to-do signal that coordinates which worker does what.
- **Workers**: stateless executors; scale horizontally; survive crashes.
- **Batcher**: groups requests under a `max_batch_size` / `max_wait_ms` policy,
  trading latency for throughput.
- **Model**: small model running on CPU, so batch size genuinely affects throughput.

Scope is deliberate: no GPU, and therefore no claims about quantization, custom
kernels, or paged attention. The measured claims are batching, backpressure,
caching, durability, and crash recovery.

## Documentation

| | |
|---|---|
| [`RESULTS.md`](RESULTS.md) | Every measurement, the methodology behind it, and the runs that turned out invalid |
| [`docs/CODE_EXPLAINED.md`](docs/CODE_EXPLAINED.md) | Walkthrough of every file and function, and why each guarantee holds. Written for a reader coming from JavaScript |

## Tech

Python · FastAPI · PostgreSQL · Redis · Alembic · Docker · Prometheus/Grafana

## Layout

```
app/
  api/routes/          HTTP endpoints (thin, delegate to services)
  services/            submission (accepting work), execution (running it), recovery
  repositories/jobs.py every statement that moves a job between states
  handlers/            one file per job type; adding a type touches nothing else
  queue.py             Redis signal transport
  models.py            the jobs table
worker/
  loop.py              the consumer loop
  reaper.py            visibility-timeout recovery, its own process
migrations/            Alembic versioned schema changes
load/                  open-loop benchmark harness and its experiments
tests/                 mirrors app/ and worker/
docs/CODE_EXPLAINED.md line-by-line walkthrough, including why each guarantee holds
```

## Run

### The whole stack

```bash
docker compose up --build                  # API, 2 workers, reaper, Postgres, Redis,
                                           # Prometheus, Grafana
docker compose up -d --scale worker=8      # the scaling experiment
```

The first build bakes the embedding model into the image, so it downloads ~90MB from
Hugging Face. Behind a TLS-inspecting proxy that download fails on the CDN host while
the metadata succeeds; export the proxy's root certificate and point the build at it:

```bash
CORPORATE_CA_FILE=certs/root.pem docker compose up --build
```

| | |
|---|---|
| API | http://localhost:8000/docs |
| Grafana | http://localhost:3000 → *Forge / Overview* (no login) |
| Prometheus | http://localhost:9090 |

Migrations run once in their own container before the API or any worker starts, so
no replica races another through an `ALTER TABLE`. Worker replicas are anonymous by
design (no host ports, no fixed names), which is what lets `--scale` work at all.

### Locally, without containers

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` +
`uv.lock`). `uv` creates the virtual environment and installs locked versions for you.

```bash
# 1. Start the dependencies
docker run --name forge-db -e POSTGRES_PASSWORD=dev -e POSTGRES_DB=forge -p 5432:5432 -d postgres:17
docker run --name forge-redis -p 6379:6379 -d redis:8

# 2. Install deps (creates .venv from uv.lock: exact, reproducible versions)
uv sync

# 3. Configure, then create the schema
cp .env.example .env
uv run alembic upgrade head

# 4. Three processes, in three terminals
uv run uvicorn app.main:app --reload    # the API
uv run python -m worker                 # a worker (start as many as you like)
uv run python -m worker.reaper          # recovery sweeps
```

Scaling out is just more workers; they coordinate through Postgres, not with each
other. Each worker serves its own `/metrics` on 9100 (9101, 9102… if that port is
taken, so several can run on one host); the reaper uses 9200.

### Migrations

```bash
uv run alembic upgrade head                        # apply
uv run alembic revision --autogenerate -m "..."    # after editing models.py
uv run alembic check                               # fail if models and DB have drifted
uv run alembic downgrade -1                        # undo the last one
```

### Managing dependencies

```bash
uv add <package>           # add a dependency (updates pyproject.toml + uv.lock)
uv add --dev <package>     # add a dev/tooling dependency
uv remove <package>        # remove a dependency
uv lock --upgrade          # re-resolve to latest allowed versions (like `npm update`)
uv run <cmd>               # run a command inside the project's environment
```

### Code quality (run before committing)

```bash
uv run ruff format .        # format code
uv run ruff check --fix .   # lint + autofix (imports, modern syntax, bug patterns)
uv run mypy .               # strict static type checking
uv run pytest               # run tests
```

Linter/type-checker/test settings live in `pyproject.toml` (`[tool.ruff]`,
`[tool.mypy]`, `[tool.pytest.ini_options]`).

### Tests

Nothing is mocked. The guarantees are about concurrent `UPDATE` statements and one
shared clock, so the suite runs against a real Postgres and a real Redis, by
default throwaway containers via testcontainers:

```bash
uv run pytest                                  # containers (needs Docker)

uv run pytest \
  --database-url postgresql+psycopg://postgres:dev@localhost:5432/forge_test \
  --redis-url redis://localhost:6379/15        # reuse running instances instead
```

What is actually asserted: eight threads racing for one job produce exactly one
winner; `SKIP LOCKED` spreads a pool across rows instead of serialising it; a
fenced-out worker cannot overwrite a live result; a poison job dead-letters instead
of being re-driven forever; a crashed worker's job comes back; and the queue can be
rebuilt from Postgres after a `FLUSHALL`.

### Benchmarks

`load/` is an open-loop generator: arrivals are scheduled up front and sent when
due, so the generator does not throttle itself when the system slows down, which
is the mistake that makes p99 numbers flattering. It reports its own schedule slip, and
refuses to report percentiles for a run that measured the harness instead of the
system. Results and methodology are in [`RESULTS.md`](RESULTS.md).

```bash
uv run python -m load --suite scaling --rate 20 --count 160 \
  --job-type sleep --sleep-seconds 0.5 --worker-counts 1,2,4,8

uv run python -m load --suite kill --workers 4 --rate 4 --count 20 \
  --job-type sleep --sleep-seconds 5    # exits non-zero if any job is lost
```

Open `http://localhost:8000/docs` for the interactive API.

## Try it

```bash
curl -X POST localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{"job_type": "echo", "payload": {"text": "summarize this document"}}'

# Retrying with the same key returns the original job and queues nothing new.
curl -X POST localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{"job_type": "sleep", "payload": {"seconds": 2}, "idempotency_key": "demo-1"}'

curl localhost:8000/jobs        # list recent jobs
```

Kill a worker mid-job (`kill -9`) and watch the reaper return the job and another
worker finish it. That is the whole point of the design.

## Roadmap

**Phase 1: durable core**

- [x] API + PostgreSQL job store (state machine: pending/processing/done/failed)
- [x] Redis queue + worker loop
- [x] Multiple workers with concurrency-safe atomic claiming
- [x] Retries with backoff, dead-letter state
- [x] Visibility timeout + reaper (no job lost on worker crash)
- [x] Idempotent submission and fencing against zombie workers
- [x] Graceful shutdown
- [x] Integration tests for all of the above

**Phase 2: serving layer**

- [x] Local CPU model as the workload (`all-MiniLM-L6-v2`, baked into the image)
- [x] Dynamic batching (`max_batch_size` / `max_wait_ms`)
- [x] Backpressure and load shedding (429 + `Retry-After` at the queue limit)
- [x] Bounded result cache with hit-rate metrics

**Phase 3: measurement**

- [x] Prometheus metrics on the API, every worker, and the reaper
- [x] Provisioned Grafana dashboard (checked in, not clicked together)
- [x] Docker Compose stack that scales the worker pool
- [x] Open-loop load harness (`load/`)
- [x] [`RESULTS.md`](RESULTS.md): scaling curve, zero-loss kill test, latency
      percentiles, batching, overload behaviour, cache effect

## Metrics

Everything is namespaced `forge_`. Durations are histograms, never summaries: a
summary's quantiles are computed per process and cannot be aggregated, and the
headline number here is a p99 across a pool.

| Metric | What it answers |
|---|---|
| `forge_jobs_submitted_total` | arrival rate, by type |
| `forge_jobs_settled_total{status}` | completion rate; `pending` means a retry |
| `forge_jobs_rejected_total{reason}` | load shed vs client error |
| `forge_job_latency_seconds` | submission → settlement, queue wait included |
| `forge_job_duration_seconds` | the handler call alone |
| `forge_batch_size` / `forge_batch_wait_seconds` | the batching trade-off |
| `forge_jobs_recovered_total{action}` | the crash-recovery paths firing |
| `forge_jobs_fenced_total` | writes rejected from workers that lost their claim |
| `forge_queue_depth` | backlog |
| `forge_cache_lookups_total{outcome}` | cache effect on measured throughput |

Each process exposes its own endpoint and Prometheus scrapes them separately;
aggregation happens in PromQL. Workers are found by DNS A-record lookup on the
Compose service name, so `--scale` needs no config change. Multiprocess mode
(`PROMETHEUS_MULTIPROC_DIR`) is only needed if the API is ever run with more than
one uvicorn worker inside one container. See `app/metrics.py`.
