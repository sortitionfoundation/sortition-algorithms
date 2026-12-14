# ABOUTME: Shared pytest fixtures for the test suite.
# ABOUTME: Provides solver backend parametrisation, cleanup of the global random provider, and a summary
# ABOUTME: of which golden panel variant each reproducibility test matched on this platform.

from collections.abc import Callable, Iterator

import pytest

from sortition_algorithms.utils import set_random_provider
from tests.synthetic_data import ALL_BACKENDS, backend_is_usable

# lines for the golden panel variants section of the test summary
GOLDEN_MATCHES = pytest.StashKey[list[str]]()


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


@pytest.fixture
def record_golden_match(pytestconfig: pytest.Config) -> Callable[[str], None]:
    """Add a line to the golden panel variants section printed at the end of the test run."""
    return pytestconfig.stash.setdefault(GOLDEN_MATCHES, []).append


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    """Show which golden panel variant each reproducibility test matched, even when they all pass.

    This shows which platforms give which variant, so the seen_on lists in GOLDEN_PANELS can be kept up to date.
    """
    lines = config.stash.get(GOLDEN_MATCHES, [])
    if lines:
        terminalreporter.section("golden panel variants")
        for line in lines:
            terminalreporter.write_line(line)
