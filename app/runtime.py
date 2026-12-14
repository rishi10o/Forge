"""CPU thread limits for the numeric stack.

Has to run before torch or numpy are imported, because each reads its thread count
once at library initialisation.

torch and the BLAS libraries default to one thread per core, which is right for a
single process and badly wrong for a pool. Eight workers on an eight-core machine
would each start eight threads, leaving sixty-four runnable threads competing for
eight cores, and OpenMP barriers spin rather than sleep, so the surplus threads burn
the cycles the other workers need. Throughput then falls as workers are added.

Pinning each process to a small fixed number of threads makes the process the unit
of parallelism, so scaling means running more workers.
"""

import os

from app.config import settings

# torch links against OpenMP, but numpy's threading depends on which BLAS its wheel
# was built against: OpenBLAS, MKL, or Accelerate on macOS. Setting only
# OMP_NUM_THREADS leaves whichever one is underneath free to start its own pool.
_THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def limit_cpu_threads(threads: int | None = None) -> int:
    """Caps the numeric libraries' thread pools for this process.

    Returns the limit applied, so a caller can log what the process was pinned to.
    """
    limit = settings.INFERENCE_THREADS if threads is None else threads
    for name in _THREAD_LIMIT_VARS:
        os.environ[name] = str(limit)
    return limit
