# Forge: measured behaviour

Every number here was produced by `load/`, the open-loop harness in this repository,
against the real system: FastAPI, PostgreSQL 17, Redis 8, and worker processes. No
figure is estimated, and the runs that turned out to be invalid are kept below
rather than dropped, because the reason they were invalid is itself a result.

## Environment

| | |
|---|---|
| Machine | Apple M1 Pro, 10 cores (8 performance, 2 efficiency), 32 GB, macOS 26.6 |
| Runtime | Python 3.13.14, PostgreSQL 17.11, Redis 8.10.1, all on localhost |
| API | a single `uvicorn` process |
| Model | `all-MiniLM-L6-v2` via sentence-transformers, `INFERENCE_THREADS=1` |
| Visibility timeout | 60 s |
| Max attempts | 3 |

Everything shares one laptop, so the API, the database, the broker and the workers
compete for the same ten cores. That matters for reading the absolute numbers and
is discussed under [Limitations](#limitations).

## How the measurements are taken

The harness is **open loop**: arrivals are scheduled in advance at a fixed rate and
sent when due, whether or not earlier requests have come back. The alternative, a
pool of threads that each send, wait, and send again, silently throttles itself
when the system slows down, so the very moment you most want to measure is the
moment you stop generating load. That is coordinated omission, and it makes p99
numbers look far better than the system deserves.

Because the generator can itself fall behind, every run reports **schedule slip**:
how late each request was against the time it was supposed to be sent. A run whose
slip is large is measuring the harness, not the system, and the report says so
instead of printing a percentile. Three other guards reject a run outright:

- **loss**: an accepted job that never reached a terminal state,
- **no completions**: jobs accepted but nothing consuming them,
- **connection failures above 5%**: see [the accept ceiling](#the-accept-ceiling),
  where this guard first earned its place.

Throughput is computed over the **makespan** taken from database timestamps (the
first `created_at` to the last `updated_at`), not over wall-clock time including
the harness's own polling, which would understate it.

Each experiment starts by truncating the jobs table and deleting the queue keys,
and prints what it cleared. This is not hygiene for its own sake; see
[the contaminated run](#the-run-that-measured-nothing).

---

## 1. Scaling: does a backlog drain proportionally faster?

Workload: `sleep` with a 0.5 s service time, offered at 20/s, 160 jobs, repeated at
each pool size. A fixed, known service time is the point. The embedding handler's
speed varies with batching and caching, which would confound the thing being
measured; a handler that sleeps for exactly half a second makes this a clean
question about the coordination path (claim, execute, settle) and nothing else.

The offered rate is held constant across the curve, and deliberately set above what
even eight workers can absorb (8 x 2/s = 16/s) but well below what the API can
accept. That keeps the **worker pool** the bottleneck at every point. If the rate
rose with the pool size, the curve would be measuring the generator.

| Workers | Throughput | Speedup | Efficiency | e2e p50 | e2e p99 | Lost |
|--------:|-----------:|--------:|-----------:|--------:|--------:|-----:|
| 1 | 1.8/s | 1.00x | 100% | 39,958 ms | 80,461 ms | 0 |
| 2 | 3.7/s | 2.06x | 103% | 17,676 ms | 36,572 ms | 0 |
| 4 | 7.3/s | 4.06x | 101% | 7,405 ms | 14,874 ms | 0 |
| 8 | 14.1/s | 7.83x | 98% | 2,104 ms | 4,420 ms | 0 |

Near-linear to eight workers: **7.83x from 8x the workers, 98% efficiency**. No job
was lost or retried at any point, and generator slip stayed at or below 40 ms p99,
so the latencies are the system's own.

The residual is visible if you invert the throughput. One worker spends 555 ms per
job against 500 ms of sleeping, so coordination costs **55 ms per job**; at eight
workers it is 67 ms. That 12 ms of growth is the contention the design is meant to
bound: eight workers competing for the same claimable rows. `FOR UPDATE SKIP
LOCKED` is what keeps it at 12 ms instead of serialising the pool: a worker that
finds a row locked steps over it rather than queueing behind it. Without `SKIP
LOCKED` this curve would flatten early, because every worker would be waiting on
whichever worker was slowest.

## 2. Crash recovery: a worker is SIGKILLed mid-execution

This is the experiment the visibility timeout exists for. Four workers, `sleep`
jobs of 5 s, 20 jobs at 4/s; one worker is `SIGKILL`ed partway through the arrival
phase. The long service time is deliberate; it makes it near-certain the victim
dies **holding a claim**. An earlier attempt with 0.5 s jobs killed a worker that
happened to be between jobs, which proves nothing.

`SIGKILL` cannot be caught, so graceful shutdown is not available: the victim
cannot release its claim, log anything, or tell anyone. The job is simply owned by
a process that no longer exists.

| Accepted | Completed | Failed | Retried | Lost | e2e p50 | e2e max |
|---------:|----------:|-------:|--------:|-----:|--------:|--------:|
| 20 | 20 | 0 | 1 | 0 | 18,100 ms | 74,752 ms |

**Zero loss.** Three independent sources agree on the mechanism:

- the harness reports exactly one job needing a retry;
- the database, inspected before anything reset it, holds every row `done` with
  `max(attempts) = 2` and exactly one row at `attempts > 1`;
- the reaper logged `1 locks expired` on the sweep 60 s after the kill.

The cost is in the last column. One job took 74.75 s against a median of 18.1 s:
the 60 s visibility timeout, plus re-claim and a second 5 s execution. That is the
honest trade: the timeout has to be long enough that a slow worker is not
declared dead while it is still working, so a genuine crash is paid for in latency
on the affected job, not in lost work.

What breaks without this: the job stays `processing` forever. Nothing is retrying
it, because from the database's point of view someone already owns it, and that
owner will never come back to say otherwise.

## 3. Batching: throughput against batch size

Workload: `embed`, two workers, offered at 40/s, 400 jobs per point.

| Max batch | Throughput | e2e p50 | Verdict |
|----------:|-----------:|--------:|---------|
| 1 | 6.5/s | 988 ms | ok |
| 4 | 8.9/s | 428 ms | ok |
| 16 | 32.4/s | 1,630 ms | ok |
| 32 | -- | -- | invalid: 35% connection failures |

Batching a transformer is close to free on the margin: the per-call overhead and
the matrix setup are paid once per batch rather than once per item. Going from one
to sixteen gives **5x the throughput**.

**The knee was not found.** Throughput was still climbing steeply at 16, and the 32
point failed its transport guard, so the size at which extra latency stops buying
throughput remains unmeasured. Reporting 16 as optimal would be reading a maximum
off the edge of the data.

The p50 column is not monotonic, which is worth reading carefully rather than
smoothing over. At batch 1 the system is saturated and jobs queue, so latency is
mostly waiting. At batch 4 it keeps up and latency drops. At 16 the median rises
again to 1.6 s, with a five-fold throughput gain, because each job now waits for
its batch to assemble and then for the whole batch to be encoded. That is the
latency-for-throughput trade made explicit, and it is why `MAX_WAIT_MS` exists: it
bounds how long the first job in a batch can be held hostage waiting for company.

## 4. The result cache

Workload: `embed`, two workers, offered at 30/s, 300 jobs, run twice, once with
every payload unique, once with every payload a duplicate.

| Duplicates | Throughput | e2e p50 | e2e p99 |
|-----------:|-----------:|--------:|--------:|
| 0% | 26.3/s | 556 ms | 2,063 ms |
| 100% | 29.5/s | 201 ms | 722 ms |

**Median latency falls 64%, p99 falls 65%.** Throughput rises only 12%, and that
understates the cache: at 30/s offered the run was close to the offered ceiling, so
there was little headroom for throughput to show the gain. The latency columns are
the real signal.

The workload generator gives duplicate and unique payloads the same text length on
purpose. Encoding cost scales with sequence length, so if duplicates were shorter,
part of this improvement would be the shorter strings rather than the cache, and
the comparison would be worthless.

## 5. Load shedding under overload

Workload: `embed`, one worker (about 22/s of capacity), offered at 45/s, roughly
double what the system can serve, with the queue depth capped at 100.

| Offered | Accepted | Shed (429) | Completed | Lost | accept p50 | accept p99 | e2e p50 | e2e p99 |
|--------:|---------:|-----------:|----------:|-----:|-----------:|-----------:|--------:|--------:|
| 900 | 650 | 250 | 650 | 0 | 36 ms | 499 ms | 2,349 ms | 5,116 ms |

Under 2x overload the system refused 28% of the offered work with `429` and a
`Retry-After` header, and **everything it accepted, it completed**. No transport
errors: every rejection was a decision the API made and answered, not a connection
it dropped.

The two latency pairs are the point. Rejection is cheap at a 36 ms median, so a
client learns quickly and can back off. And end-to-end latency for accepted work
stays bounded at 2.3 s median, 5.1 s p99, instead of growing without limit as the
backlog does. An unbounded queue would have accepted all 900, reported a cheerful
201 response to each, and then delivered latencies that grew until the client gave
up, having promised work it had no capacity to do. Shedding converts that into an
honest, immediate refusal.

This is also why admission control is checked against queue depth rather than a
request-rate limit: the queue depth is the actual measure of how far behind the
system is.

---

## Two runs that measured nothing

Both are kept because each produced a permanent change to the harness.

### The accept ceiling

An early scaling attempt offered 500 requests/s. The results looked catastrophic
and arbitrary (throughput of 0.03/s, end-to-end latencies over an hour), and the
cause was not the system under test. A rate ladder against a single `uvicorn`
process found where it actually breaks:

| Offered | Accepted | Connection failures |
|--------:|---------:|--------------------:|
| 50/s | 400/400 | 0 |
| 100/s | 586/800 | 154 (19%) |
| 150/s | 346/1200 | 774 (65%) |
| 200/s | 306/1600 | 1175 (73%) |

**The accept ceiling on this host is between 50 and 100 requests/s.** Past it,
requests fail below HTTP (refused or reset by the socket layer) and the ones
that survive are not a sample of the offered load but of which requests won a
socket. Percentiles over survivors are survivorship bias with a decimal point.

This is why the harness now fails any run where more than 5% of submissions never
reached the API. A 429 is a result, because the server considered the request and
declined it; a refused connection is the absence of one. Every rate in this
document sits below the ceiling for that reason.

### The run that measured nothing

A capacity ladder using `echo`, the cheapest handler there is, reported 14.6
jobs/s and 20-second latencies. The worker log explained it: the workers were
downloading a transformer model and grinding through **5,715 leftover `embed` job
rows** from an aborted earlier run. The `echo` jobs being measured were queued
behind someone else's backlog.

Nothing in the output hinted at this. The run completed, lost nothing, and reported
a verdict of ok; it was simply answering a different question than the one asked.
That is worse than a crash, which at least announces itself. Every experiment now
truncates the jobs table and clears the queue keys first, and prints what it found;
a non-zero count is a warning that the previous run did not finish cleanly and its
numbers deserve suspicion too.

---

## Limitations

- **One machine.** The API, PostgreSQL, Redis, the workers and the load generator
  all share ten cores. Beyond about four workers they are competing with the
  database and the generator, so the absolute throughput figures are a floor, and
  the 98% scaling efficiency at eight workers holds despite that contention rather
  than in its absence.
- **A single API process.** The roughly 50/s accept ceiling is a property of one
  `uvicorn` process on this laptop, not of the design. Multiple workers behind a
  load balancer would move it; that changes nothing about the queue.
- **The batch knee is unmeasured.** Throughput was still rising at a batch of 16.
- **Short runs.** Each point is one run of a few hundred jobs. Enough to separate
  1.8/s from 14.1/s; not enough for confidence intervals on a 12% difference. The
  cache throughput figure in particular should be read as directional, while its
  latency figures are large enough to trust.
- **`sleep` is not `embed`.** The scaling curve deliberately uses a fixed service
  time to isolate coordination cost. It says how the pipeline scales, not how fast
  the model is.

## Reproducing

Requires PostgreSQL and Redis reachable at the URLs in `.env`, and migrations
applied. Each command starts by resetting state.

```bash
uv run uvicorn app.main:app --port 8000 &
uv run python -m worker.reaper &

# 1. scaling curve
uv run python -m load --suite scaling --rate 20 --count 160 \
  --job-type sleep --sleep-seconds 0.5 --worker-counts 1,2,4,8

# 2. crash recovery
uv run python -m load --suite kill --workers 4 --rate 4 --count 20 \
  --job-type sleep --sleep-seconds 5

# 3. batch sweep
uv run python -m load --suite batch --workers 2 --rate 40 --count 400 \
  --batch-sizes 1,4,16

# 4. cache effect
uv run python -m load --suite cache --workers 2 --rate 30 --count 300

# 5. load shedding
MAX_QUEUE_DEPTH=100 uv run uvicorn app.main:app --port 8000 &
uv run python -m load --suite overload --workers 1 --rate 45 --count 900
```

The harness exits non-zero if any accepted job is lost, so the kill test works as a
CI check without anyone reading the output.
