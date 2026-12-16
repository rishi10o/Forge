"""Sentence embedding, the workload the serving layer exists for.

The only handler where batch size changes throughput: encoding sixteen sentences is
one pass over a padded matrix rather than sixteen passes, so most of the per-call
overhead is paid once.

The model is loaded lazily and kept for the life of the process. Loading takes
seconds and hundreds of megabytes, so loading per job would mean the benchmark was
measuring model loads. Loading at import time would be worse: the API imports every
handler module to populate the registry, so it would end up holding a model it never
calls and multiplying deployment memory by the number of API replicas.
"""

import hashlib
import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from app import metrics, runtime
from app.cache import CacheStats, ResultCache
from app.config import settings
from app.handlers.base import (
    HandlerError,
    HandlerRequest,
    InvalidPayloadError,
    JobResult,
)
from app.handlers.registry import register

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

JOB_TYPE = "embed"
MAX_TEXT_CHARS = 8_192

# 128 bits. Long enough that a collision is not a thing that happens, short enough
# that the key does not become a second copy of the input, which is the whole
# reason for hashing rather than keying on the text.
_DIGEST_BYTES = 16

_model: "SentenceTransformer | None" = None
_load_lock = threading.Lock()
_results = ResultCache[JobResult](capacity=settings.CACHE_MAX_ENTRIES)


def validate(payload: Mapping[str, Any]) -> None:
    _text_of(payload)


def _text_of(payload: Mapping[str, Any]) -> str:
    text = payload.get("text")
    if not isinstance(text, str):
        raise InvalidPayloadError(f"'text' must be a string, got {type(text).__name__}")
    if not text.strip():
        raise InvalidPayloadError("'text' must not be empty")
    if len(text) > MAX_TEXT_CHARS:
        raise InvalidPayloadError(f"'text' exceeds {MAX_TEXT_CHARS} characters")
    return text


def load_model() -> "SentenceTransformer":
    """Returns the process-wide model, loading it on first use.

    Double-checked under a lock: the worker is single-threaded, but FastAPI runs sync
    endpoints in a threadpool, so anything that reached this from the API side could
    otherwise start two loads and hold two copies in memory.

    Public so a worker pool dedicated to this type can pre-warm at startup and keep
    the load out of the first job's latency.
    """
    global _model
    if _model is not None:
        return _model

    with _load_lock:
        if _model is None:
            # Before the import, not after: torch reads its thread count once, at
            # initialisation. See app/runtime.py for why a pool of workers must not
            # each take every core.
            runtime.limit_cpu_threads()
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(settings.EMBEDDING_MODEL, device="cpu")
    return _model


def _cache_key(text: str) -> str:
    """Keys on the model as well as the text.

    An embedding is only reproducible for a fixed model, so a key that ignored it
    would keep serving the previous model's vectors after a model change, silently
    and mixed in with the new ones.
    """
    digest = hashlib.blake2b(text.encode(), digest_size=_DIGEST_BYTES).hexdigest()
    return f"{settings.EMBEDDING_MODEL}:{digest}"


def cache_stats() -> CacheStats:
    return _results.stats()


def embed(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
    # Validated up front so a bad payload cannot be discovered halfway through and
    # take the rest of the batch down with it.
    texts = [_text_of(request.payload) for request in requests]
    keys = [_cache_key(text) for text in texts]

    hits = [_results.get(key) for key in keys]
    misses = [index for index, hit in enumerate(hits) if hit is None]

    metrics.cache_lookups.labels("hit").inc(len(keys) - len(misses))
    metrics.cache_lookups.labels("miss").inc(len(misses))

    # Only the misses reach the model, and only once per distinct text. Repeats
    # already in the cache never get here; repeats that miss together in this
    # batch would otherwise be encoded side by side and the second put would
    # overwrite the first.
    fresh: dict[int, JobResult] = {}
    if misses:
        representatives: list[int] = []
        seen: set[str] = set()
        for index in misses:
            key = keys[index]
            if key in seen:
                continue
            seen.add(key)
            representatives.append(index)

        encoded = _encode([texts[index] for index in representatives])
        by_key = {
            keys[index]: result for index, result in zip(representatives, encoded, strict=True)
        }
        for key, result in by_key.items():
            _results.put(key, result)
        for index in misses:
            fresh[index] = by_key[keys[index]]
        metrics.cache_entries.set(_results.stats().entries)

    # One result per request, in request order: results are scattered back to job
    # ids by position, so the shape of this list is the contract.
    return [
        {**hit, "cached": True} if hit is not None else {**fresh[index], "cached": False}
        for index, hit in enumerate(hits)
    ]


def _encode(texts: Sequence[str]) -> list[JobResult]:
    model = load_model()
    try:
        vectors = model.encode(
            list(texts),
            # One pass over the whole batch. Letting the library re-chunk would undo
            # the batching decision the serving layer already made.
            batch_size=len(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        # Retryable: an allocation failure or a transient load problem may well
        # succeed on a smaller batch later.
        raise HandlerError(f"embedding failed: {exc}") from exc

    return [
        {
            "embedding": vector.tolist(),
            "dimensions": len(vector),
            "model": settings.EMBEDDING_MODEL,
        }
        for vector in vectors
    ]


register(JOB_TYPE, embed, batchable=True, validate=validate)
