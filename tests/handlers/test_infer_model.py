"""The embedding handler with the real model.

Marked slow: the first test pays the load, which is seconds. Skip the file with
`-m "not slow"` during the inner loop. It earns its place because what needs
verifying is that a batch reaches the model as one call and comes back scattered to
the right jobs, and a stubbed model would only prove the stub does that.
"""

from collections.abc import Iterator
from uuid import uuid4

import pytest

from app.config import settings
from app.handlers import infer
from app.handlers.base import HandlerRequest

pytestmark = pytest.mark.slow

DIMENSIONS = 384


@pytest.fixture(autouse=True)
def empty_cache() -> Iterator[None]:
    """The cache is process-wide, so leaving entries behind would couple tests."""
    infer._results.clear()
    yield
    infer._results.clear()


def _request(text: str) -> HandlerRequest:
    return HandlerRequest(job_id=uuid4(), payload={"text": text})


def _similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def test_embedding_one_text(model: object) -> None:
    (result,) = infer.embed([_request("a distributed task queue")])

    assert result["dimensions"] == DIMENSIONS
    assert len(result["embedding"]) == DIMENSIONS
    assert result["model"] == settings.EMBEDDING_MODEL


def test_vectors_come_back_normalised(model: object) -> None:
    (result,) = infer.embed([_request("unit length")])

    magnitude = sum(value**2 for value in result["embedding"]) ** 0.5
    # Normalised at encode time, so a cosine similarity downstream is a dot product.
    assert magnitude == pytest.approx(1.0, abs=1e-5)


def test_a_batch_returns_one_result_per_request_in_order(model: object) -> None:
    results = infer.embed([_request(text) for text in ("postgres", "redis", "postgres")])

    assert len(results) == 3
    # Position is how results are scattered back to job ids, so identical inputs
    # landing on identical vectors is the property that makes that safe.
    assert results[0]["embedding"] == results[2]["embedding"]
    assert results[0]["embedding"] != results[1]["embedding"]


def test_batching_does_not_change_the_answer(model: object) -> None:
    alone = infer.embed([_request("claimed the job")])[0]

    batched = infer.embed([_request("claimed the job"), _request("something else")])[0]

    # If padding a batch shifted the vectors, throughput would have been bought with
    # correctness, and every cached result would depend on its batch-mates.
    assert _similarity(alone["embedding"], batched["embedding"]) == pytest.approx(1.0, abs=1e-4)


def test_related_sentences_land_closer_than_unrelated_ones(model: object) -> None:
    close_a, close_b, far = infer.embed(
        [
            _request("the worker claimed the job"),
            _request("a worker picked up the task"),
            _request("blueberry pancakes with maple syrup"),
        ]
    )

    assert _similarity(close_a["embedding"], close_b["embedding"]) > _similarity(
        close_a["embedding"], far["embedding"]
    )


def test_the_model_is_loaded_once_per_process(model: object) -> None:
    # Loading per job would dominate every measurement taken of this handler, and
    # the API imports this module too, so it must never load a model it will not use.
    assert infer.load_model() is model


def test_a_repeated_text_is_served_from_the_cache(model: object) -> None:
    first = infer.embed([_request("the same sentence")])[0]

    second = infer.embed([_request("the same sentence")])[0]

    assert first["cached"] is False
    assert second["cached"] is True
    assert second["embedding"] == first["embedding"]


def test_only_the_uncached_part_of_a_batch_reaches_the_model(model: object) -> None:
    infer.embed([_request("warm")])
    before = infer.cache_stats()

    results = infer.embed([_request("warm"), _request("cold"), _request("warm")])

    after = infer.cache_stats()
    assert [result["cached"] for result in results] == [True, False, True]
    assert after.hits - before.hits == 2
    assert after.misses - before.misses == 1


def test_a_cached_vector_matches_a_freshly_computed_one(model: object) -> None:
    fresh = infer.embed([_request("consistency matters")])[0]

    infer._results.clear()
    recomputed = infer.embed([_request("consistency matters")])[0]

    # A cache that returned anything different would be trading correctness for
    # throughput, which is not a trade worth making.
    assert recomputed["embedding"] == fresh["embedding"]


def test_the_cache_key_is_scoped_to_the_model(
    model: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_before = infer._cache_key("text")

    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "some/other-model")

    # Otherwise a model change would keep serving the old model's vectors, silently
    # and mixed in with new ones.
    assert infer._cache_key("text") != key_before
