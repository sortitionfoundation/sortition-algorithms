# ABOUTME: Shared pytest fixtures for the test suite.
# ABOUTME: Provides solver backend parametrisation and cleanup of the global random provider.

from collections.abc import Iterator

import pytest

from sortition_algorithms.utils import set_random_provider
from tests.synthetic_data import ALL_BACKENDS, backend_is_usable


@pytest.fixture(params=ALL_BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    """Each solver backend in turn, skipping the ones that cannot run on this machine."""
    if not backend_is_usable(request.param):
        pytest.skip(f"solver backend {request.param} is not usable on this machine")
    return str(request.param)


@pytest.fixture
def unseeded_afterwards() -> Iterator[None]:
    """Put the global random provider back to its unseeded state after a test that seeds it."""
    yield
    set_random_provider(0)
