"""Payload validation, which runs at submission rather than at execution.

Cheap to test and worth testing carefully, because it is what keeps a malformed
payload out of a batch. A handler failure fails every job in its batch, so one bad
request reaching a worker would dead-letter its batch-mates.
"""

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import pytest

from app import handlers
from app.handlers import infer, sleep
from app.handlers.base import HandlerRequest, InvalidPayloadError


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": "   "},
        {"text": 42},
        {"text": None},
        {"text": ["a", "list"]},
        {"text": "x" * (infer.MAX_TEXT_CHARS + 1)},
    ],
)
def test_embed_rejects_a_payload_it_cannot_use(payload: Mapping[str, Any]) -> None:
    with pytest.raises(InvalidPayloadError):
        infer.validate(payload)


def test_embed_accepts_a_reasonable_payload() -> None:
    infer.validate({"text": "a sentence"})


@pytest.mark.parametrize(
    "payload",
    [
        {"seconds": -1},
        {"seconds": sleep.MAX_SLEEP_SECONDS + 1},
        {"seconds": "soon"},
        {"seconds": None},
    ],
)
def test_sleep_rejects_a_duration_it_will_not_honour(payload: Mapping[str, Any]) -> None:
    with pytest.raises(InvalidPayloadError):
        sleep.validate(payload)


def test_sleep_defaults_when_no_duration_is_given() -> None:
    sleep.validate({})


def test_an_invalid_payload_is_permanent_not_transient() -> None:
    """The execution path keys off this hierarchy.

    PermanentError is dead-lettered on the spot; anything else is retried. A payload
    that can never work must not consume three attempts and two backoffs first.
    """
    assert issubclass(InvalidPayloadError, handlers.PermanentError)


def test_a_type_without_a_validator_is_left_alone() -> None:
    # Validation is opt-in: most types cannot be handed anything they choke on, and
    # requiring a validator everywhere would be ceremony.
    assert handlers.get("echo").validate is None


def test_a_batchable_type_declares_itself() -> None:
    # The serving layer reads this to decide whether holding jobs back can pay off.
    assert handlers.get("embed").batchable is True
    assert handlers.get("sleep").batchable is False


def test_the_registry_exposes_every_known_type() -> None:
    assert set(handlers.registered_types()) >= {"echo", "sleep", "embed"}


def test_registering_a_duplicate_type_is_refused() -> None:
    # Silently replacing a handler would make the behaviour depend on import order.
    with pytest.raises(ValueError, match="already registered"):
        handlers.register("echo", lambda requests: [])


def test_an_unknown_type_raises_rather_than_returning_none() -> None:
    with pytest.raises(handlers.UnknownJobTypeError):
        handlers.get("no-such-type")


def test_the_single_job_contract_lifts_into_the_batch_contract() -> None:
    results = handlers.get("echo").run(
        [
            HandlerRequest(job_id=uuid4(), payload={"a": 1}),
            HandlerRequest(job_id=uuid4(), payload={"b": 2}),
        ]
    )

    # per_item exists so a handler that has no use for batching still presents the
    # sequence signature, and the engine never has to branch on which kind it has.
    assert results == [{"echo": {"a": 1}}, {"echo": {"b": 2}}]
