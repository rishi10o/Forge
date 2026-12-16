"""Embedding cache behaviour that does not need the model loaded."""

from collections.abc import Sequence
from uuid import uuid4

import pytest

from app.cache import ResultCache
from app.handlers import infer
from app.handlers.base import HandlerRequest, JobResult


def test_one_batch_encodes_each_distinct_text_once(monkeypatch: pytest.MonkeyPatch) -> None:
    encoded: list[list[str]] = []

    def fake_encode(texts: Sequence[str]) -> list[JobResult]:
        encoded.append(list(texts))
        return [
            {"embedding": [float(len(text))], "dimensions": 1, "model": "test"} for text in texts
        ]

    monkeypatch.setattr(infer, "_encode", fake_encode)
    monkeypatch.setattr(infer, "_results", ResultCache[JobResult](capacity=8))

    requests = [
        HandlerRequest(job_id=uuid4(), payload={"text": text})
        for text in ("alpha", "beta", "alpha")
    ]

    results = list(infer.embed(requests))

    assert encoded == [["alpha", "beta"]]
    assert not any(result["cached"] for result in results)
    assert results[0]["embedding"] == results[2]["embedding"]

    again = list(infer.embed([HandlerRequest(job_id=uuid4(), payload={"text": "alpha"})]))

    assert encoded == [["alpha", "beta"]]
    assert again[0]["cached"] is True
