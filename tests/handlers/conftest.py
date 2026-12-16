import pytest

from app.handlers import infer


@pytest.fixture(scope="session")
def model() -> object:
    """Loads the embedding model once for the whole session.

    Session-scoped because the load is the expensive part and the handler caches it
    per process anyway; a per-test fixture would suggest otherwise.
    """
    return infer.load_model()
