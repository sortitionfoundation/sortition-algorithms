# ABOUTME: Tests that a random seed makes a selection reproducible, within a process and across processes.
# ABOUTME: Covers the legacy, maximin and nash algorithms on every solver backend usable on this machine.

import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest

from sortition_algorithms.utils import GenRandom, GenSecrets, random_provider, set_random_provider
from tests.reproducibility_runner import GOLDEN_SEEDS, select_panels
from tests.synthetic_data import ALL_BACKENDS, backend_is_usable

REPO_ROOT = Path(__file__).parent.parent

# The legacy algorithm does not use a solver, so it is only run once.
ALGORITHM_BACKENDS = [
    ("legacy", "highspy"),
    *((algorithm, backend) for algorithm in ("maximin", "nash") for backend in ALL_BACKENDS),
]

# The panel each seed selects from the medium synthetic dataset.
#
# This is a tripwire, not a specification. The values depend on how the solver libraries
# break ties, so upgrading highspy, cvxpy, scs or numpy can legitimately change them, as
# can any change to the order in which the algorithms build their models. If that happens,
# and the other tests in this file still pass, regenerate with:
#
#     uv run python -m tests.reproducibility_runner golden [backend]
#
# Backends with no entry here are reported as expected failures, showing the panels they gave.
GOLDEN_PANELS: dict[tuple[str, str], dict[int, list[str]]] = {
    ("legacy", "highspy"): {
        1: ["p000", "p001", "p004", "p017", "p027", "p031", "p036", "p042", "p043", "p051"],
        2: ["p000", "p002", "p007", "p015", "p016", "p024", "p032", "p038", "p042", "p059"],
        3: ["p000", "p002", "p018", "p022", "p029", "p034", "p035", "p038", "p043", "p046"],
    },
    ("maximin", "highspy"): {
        1: ["p000", "p013", "p023", "p025", "p027", "p031", "p039", "p040", "p042", "p057"],
        2: ["p002", "p004", "p008", "p016", "p028", "p035", "p040", "p042", "p051", "p052"],
        3: ["p000", "p010", "p016", "p021", "p033", "p040", "p041", "p045", "p051", "p052"],
    },
    ("nash", "highspy"): {
        1: ["p000", "p004", "p013", "p019", "p021", "p028", "p035", "p040", "p042", "p051"],
        2: ["p005", "p006", "p013", "p022", "p023", "p025", "p031", "p034", "p043", "p047"],
        3: ["p006", "p009", "p013", "p026", "p032", "p034", "p037", "p048", "p052", "p056"],
    },
}


@pytest.fixture(params=ALGORITHM_BACKENDS, ids=lambda pair: f"{pair[0]}-{pair[1]}")
def algorithm_and_backend(request: pytest.FixtureRequest) -> tuple[str, str]:
    algorithm, backend = request.param
    if not backend_is_usable(backend):
        pytest.skip(f"solver backend {backend} is not usable on this machine")
    return algorithm, backend


@cache
def first_selection(algorithm: str, backend: str, seed: int) -> list[str]:
    """The panel from one seeded selection, shared between tests so each is only computed once."""
    return select_panels(algorithm, backend, seed)[0]


def select_panels_in_fresh_process(
    algorithm: str, backend: str, seed: int, hash_seed: int, output_path: Path
) -> object:
    """Run the selection in a new Python process whose string hashing is seeded with hash_seed."""
    # the output is not captured here, so that pytest captures it and shows it if the process fails
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "tests.reproducibility_runner",
            "select",
            algorithm,
            backend,
            str(seed),
            str(output_path),
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
        check=True,
    )
    return json.loads(output_path.read_text())


@pytest.mark.slow
@pytest.mark.usefixtures("unseeded_afterwards")
class TestSeededSelection:
    def test_same_seed_gives_same_panel_in_one_process(self, algorithm_and_backend: tuple[str, str]) -> None:
        """Running twice with the same seed selects exactly the same people."""
        algorithm, backend = algorithm_and_backend

        first = first_selection(algorithm, backend, 1)
        second = select_panels(algorithm, backend, seed=1)

        assert [first] == second

    def test_same_seed_gives_same_panel_in_fresh_processes(
        self, algorithm_and_backend: tuple[str, str], tmp_path: Path
    ) -> None:
        """Separate runs of the program with the same seed select the same people.

        Each Python process orders its sets of strings differently, so this catches
        any dependence on that order, which a test within one process cannot.
        """
        algorithm, backend = algorithm_and_backend

        first = select_panels_in_fresh_process(algorithm, backend, 1, hash_seed=1, output_path=tmp_path / "first.json")
        second = select_panels_in_fresh_process(
            algorithm, backend, 1, hash_seed=2, output_path=tmp_path / "second.json"
        )

        assert first == second
        assert first == [first_selection(algorithm, backend, 1)]

    def test_different_seeds_give_different_panels(self, algorithm_and_backend: tuple[str, str]) -> None:
        """The seed really drives the choice: three seeds do not all select the same people."""
        algorithm, backend = algorithm_and_backend

        panels = {tuple(first_selection(algorithm, backend, seed)) for seed in GOLDEN_SEEDS}

        assert len(panels) >= 2

    def test_seed_gives_expected_panel(self, algorithm_and_backend: tuple[str, str]) -> None:
        """Each seed selects the panel recorded in GOLDEN_PANELS - see the comment there if this fails."""
        algorithm, backend = algorithm_and_backend

        actual = {seed: first_selection(algorithm, backend, seed) for seed in GOLDEN_SEEDS}

        if (algorithm, backend) not in GOLDEN_PANELS:
            pytest.xfail(f"no golden panels recorded for {algorithm} on {backend}; this run gave {actual}")
        assert actual == GOLDEN_PANELS[algorithm, backend]

    @pytest.mark.parametrize("algorithm", ["maximin", "nash"])
    def test_same_seed_gives_same_list_of_panels(self, algorithm: str, backend: str) -> None:
        """Asking for several panels at once is just as reproducible as asking for one."""
        first = select_panels(algorithm, backend, seed=1, number_selections=5)
        second = select_panels(algorithm, backend, seed=1, number_selections=5)

        assert len(first) == 5
        assert first == second


@pytest.mark.usefixtures("unseeded_afterwards")
class TestRandomProvider:
    @staticmethod
    def draw_some_numbers() -> list[float | int | str]:
        provider = random_provider()
        return [
            provider.uniform(0.0, 1.0),
            provider.randbelow(1000),
            provider.randint(),
            provider.choice(["a", "b", "c", "d", "e"]),
            provider.uniform(0.99, 1.0),
        ]

    def test_reseeding_repeats_the_sequence(self) -> None:
        """Setting the same seed again replays exactly the same random numbers."""
        set_random_provider(42)
        first = self.draw_some_numbers()
        set_random_provider(42)
        second = self.draw_some_numbers()

        assert first == second

    def test_different_seeds_give_different_sequences(self) -> None:
        """Different seeds lead to different random numbers."""
        set_random_provider(42)
        first = self.draw_some_numbers()
        set_random_provider(43)
        second = self.draw_some_numbers()

        assert first != second

    def test_non_zero_seed_uses_the_seeded_generator(self) -> None:
        set_random_provider(42)

        assert isinstance(random_provider(), GenRandom)

    @pytest.mark.parametrize("seed", [0, None])
    def test_no_seed_uses_the_secrets_module(self, seed: int | None) -> None:
        """A seed of zero or None means a real, unrepeatable, selection."""
        set_random_provider(42)
        set_random_provider(seed)

        assert isinstance(random_provider(), GenSecrets)
