# ABOUTME: Property tests for the distributions over panels produced by the maximin and nash algorithms.
# ABOUTME: Compares them against an independent oracle and hand-computed values on synthetic datasets.

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import pytest

from sortition_algorithms.committee_generation import (
    find_distribution_maximin,
    find_distribution_nash,
    standardize_distribution,
)
from sortition_algorithms.core import lottery_rounding, run_stratification
from sortition_algorithms.utils import set_random_provider
from tests.helpers import allocation_feasible, calculate_marginals, distribution_okay
from tests.synthetic_data import (
    UNCOVERABLE_PERSON,
    Dataset,
    households_dataset,
    medium_dataset,
    oracle_maximin,
    oracle_nash,
    person_types,
    separating_dataset,
    small_oracle_dataset,
    smallest_quota_ratio,
    uncoverable_dataset,
)

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("unseeded_afterwards")]

ALGORITHMS = {"maximin": find_distribution_maximin, "nash": find_distribution_nash}
DATASETS: dict[str, Callable[[], Dataset]] = {
    "small_oracle": small_oracle_dataset,
    "separating": separating_dataset,
    "medium": medium_dataset,
    "households": households_dataset,
    "uncoverable": uncoverable_dataset,
}
ORACLE_DATASETS = ("small_oracle", "separating")
EVERYONE_COVERED_DATASETS = ("small_oracle", "separating", "medium", "households")
SEEDS = (1, 2)

# the maximin algorithm stops when it is within 0.0005 of the optimum
MAXIMIN_TOLERANCE = 1e-3
# The nash tolerances are empirical: they are what the algorithm achieves on these datasets,
# and are much tighter than its stopping rule (EPS_NASH = 0.1) guarantees. A change of solver
# version or backend that stops the algorithm an iteration earlier can legitimately need them loosened.
NASH_WELFARE_TOLERANCE = 1e-2
NASH_PROBABILITY_TOLERANCE = 5e-3


@dataclass
class Distribution:
    dataset: Dataset
    committees: list[frozenset[str]]
    probabilities: list[float]
    marginals: dict[str, float]

    @property
    def lowest_probability(self) -> float:
        return min(self.marginals.values())

    @property
    def sum_of_logs(self) -> float:
        return sum(math.log(probability) for probability in self.marginals.values())


@cache
def find_distribution(dataset_name: str, algorithm: str, backend: str, seed: int) -> Distribution:
    """Run the algorithm once per combination and share the result between tests."""
    dataset = DATASETS[dataset_name]()
    set_random_provider(seed)
    committees, probabilities, _ = ALGORITHMS[algorithm](
        dataset.features,
        dataset.people,
        dataset.number_people_wanted,
        dataset.address_columns,
        backend,
    )
    committees, probabilities = standardize_distribution(committees, probabilities)
    marginals = calculate_marginals(dataset.people, committees, probabilities)
    return Distribution(dataset, committees, probabilities, marginals)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
class TestAnyDistribution:
    """Properties every distribution over panels must have, whichever algorithm produced it."""

    @pytest.mark.parametrize("dataset_name", DATASETS)
    def test_every_panel_is_feasible(self, dataset_name: str, algorithm: str, backend: str, seed: int) -> None:
        """Every panel that could be drawn has the right size, meets all quotas and splits no household,
        and the panel probabilities sum to one."""
        distribution = find_distribution(dataset_name, algorithm, backend, seed)
        dataset = distribution.dataset

        distribution_okay(
            distribution.committees,
            distribution.probabilities,
            dataset.features,
            dataset.people,
            dataset.number_people_wanted,
            dataset.address_columns,
        )

    @pytest.mark.parametrize("dataset_name", DATASETS)
    def test_selection_probabilities_sum_to_panel_size(
        self, dataset_name: str, algorithm: str, backend: str, seed: int
    ) -> None:
        """Adding up everyone's chance of selection gives the number of seats on the panel."""
        distribution = find_distribution(dataset_name, algorithm, backend, seed)

        assert sum(distribution.marginals.values()) == pytest.approx(distribution.dataset.number_people_wanted)
        assert all(0 <= probability <= 1 + 1e-9 for probability in distribution.marginals.values())

    @pytest.mark.parametrize("dataset_name", EVERYONE_COVERED_DATASETS)
    def test_everyone_has_a_chance(self, dataset_name: str, algorithm: str, backend: str, seed: int) -> None:
        """Nobody who fits in some feasible panel is left with no chance of selection."""
        distribution = find_distribution(dataset_name, algorithm, backend, seed)

        assert distribution.lowest_probability > 0.01

    def test_only_the_person_who_fits_no_panel_has_no_chance(self, algorithm: str, backend: str, seed: int) -> None:
        """Someone who cannot be on any feasible panel gets zero, and does not drag anyone else down."""
        distribution = find_distribution("uncoverable", algorithm, backend, seed)

        no_chance = {person_id for person_id, probability in distribution.marginals.items() if probability < 0.01}
        assert no_chance == {UNCOVERABLE_PERSON}
        assert distribution.marginals[UNCOVERABLE_PERSON] == pytest.approx(0, abs=1e-9)

    @pytest.mark.parametrize("dataset_name", ["small_oracle", "households"])
    def test_lottery_of_many_panels_matches_the_distribution(
        self, dataset_name: str, algorithm: str, backend: str, seed: int
    ) -> None:
        """Asking for 1000 panels returns each panel within one copy of its probability times 1000."""
        distribution = find_distribution(dataset_name, algorithm, backend, seed)
        set_random_provider(seed)

        lottery = lottery_rounding(distribution.committees, distribution.probabilities, 1000)

        assert len(lottery) == 1000
        copies = Counter(lottery)
        assert set(copies) <= set(distribution.committees)
        for committee, probability in zip(distribution.committees, distribution.probabilities, strict=True):
            assert abs(copies[committee] - probability * 1000) < 1

    def test_repeated_single_draws_select_people_at_their_probability(
        self, algorithm: str, backend: str, seed: int
    ) -> None:
        """Drawing one panel many times selects each person about as often as their probability says."""
        distribution = find_distribution("small_oracle", algorithm, backend, seed)
        set_random_provider(seed)
        number_of_draws = 2000

        times_selected: Counter[str] = Counter()
        for _ in range(number_of_draws):
            (panel,) = lottery_rounding(distribution.committees, distribution.probabilities, 1)
            times_selected.update(panel)

        # probabilities here are between 0.19 and 0.43, so one standard error is about 0.01
        for person_id, probability in distribution.marginals.items():
            assert times_selected[person_id] / number_of_draws == pytest.approx(probability, abs=0.05)


@pytest.mark.parametrize("seed", SEEDS)
class TestMaximin:
    """Maximin makes the lowest selection probability as high as it can be."""

    @pytest.mark.parametrize("dataset_name", ORACLE_DATASETS)
    def test_lowest_probability_matches_oracle(self, dataset_name: str, backend: str, seed: int) -> None:
        """The lowest selection probability equals the optimum found by exhaustive enumeration."""
        distribution = find_distribution(dataset_name, "maximin", backend, seed)

        assert distribution.lowest_probability == pytest.approx(
            oracle_maximin(distribution.dataset), abs=MAXIMIN_TOLERANCE
        )

    @pytest.mark.parametrize(
        "dataset_name,expected",
        [
            # 21 middle-aged people share at most 4 seats
            ("small_oracle", 4 / 21),
            # 30 old people share at most 4 seats
            ("medium", 2 / 15),
            # 4 women share at most 1 seat
            ("separating", 1 / 4),
        ],
    )
    def test_lowest_probability_matches_hand_calculation(
        self, dataset_name: str, expected: float, backend: str, seed: int
    ) -> None:
        """The lowest selection probability equals the tightest quota maximum divided by the people sharing it."""
        distribution = find_distribution(dataset_name, "maximin", backend, seed)

        assert smallest_quota_ratio(distribution.dataset) == pytest.approx(expected)
        assert distribution.lowest_probability == pytest.approx(expected, abs=MAXIMIN_TOLERANCE)

    def test_lowest_probability_among_people_who_fit_a_panel(self, backend: str, seed: int) -> None:
        """With someone who fits no panel, maximin still maximises the minimum over everyone else:
        the three (a, x) people share exactly one seat."""
        distribution = find_distribution("uncoverable", "maximin", backend, seed)

        lowest_coverable = min(
            probability for person_id, probability in distribution.marginals.items() if person_id != UNCOVERABLE_PERSON
        )
        assert lowest_coverable == pytest.approx(1 / 3, abs=MAXIMIN_TOLERANCE)

    @pytest.mark.parametrize("dataset_name", EVERYONE_COVERED_DATASETS)
    def test_lowest_probability_is_not_beaten_by_nash(self, dataset_name: str, backend: str, seed: int) -> None:
        """No other algorithm's distribution has a higher minimum than maximin's."""
        maximin = find_distribution(dataset_name, "maximin", backend, seed)
        nash = find_distribution(dataset_name, "nash", backend, seed)

        assert maximin.lowest_probability >= nash.lowest_probability - MAXIMIN_TOLERANCE

    def test_lowest_probability_is_clearly_above_nash_where_they_disagree(self, backend: str, seed: int) -> None:
        """On the dataset built to separate the two algorithms, maximin's minimum is 0.25 and nash's about 0.2."""
        maximin = find_distribution("separating", "maximin", backend, seed)
        nash = find_distribution("separating", "nash", backend, seed)

        assert maximin.lowest_probability > nash.lowest_probability + 0.04


@pytest.mark.parametrize("seed", SEEDS)
class TestNash:
    """Nash makes the product (so the sum of logs) of selection probabilities as high as it can be."""

    @pytest.mark.parametrize("dataset_name", ORACLE_DATASETS)
    def test_sum_of_logs_matches_oracle(self, dataset_name: str, backend: str, seed: int) -> None:
        """The sum of log probabilities equals the optimum found by exhaustive enumeration."""
        distribution = find_distribution(dataset_name, "nash", backend, seed)
        oracle_sum_of_logs, _ = oracle_nash(distribution.dataset)

        assert distribution.sum_of_logs == pytest.approx(oracle_sum_of_logs, abs=NASH_WELFARE_TOLERANCE)

    @pytest.mark.parametrize("dataset_name", ORACLE_DATASETS)
    def test_each_persons_probability_matches_oracle(self, dataset_name: str, backend: str, seed: int) -> None:
        """The nash optimum is unique, so every person's probability equals the oracle's for their type."""
        distribution = find_distribution(dataset_name, "nash", backend, seed)
        _, oracle_type_probabilities = oracle_nash(distribution.dataset)

        for person_id, person_type in person_types(distribution.dataset).items():
            assert distribution.marginals[person_id] == pytest.approx(
                oracle_type_probabilities[person_type], abs=NASH_PROBABILITY_TOLERANCE
            )

    @pytest.mark.parametrize("dataset_name", EVERYONE_COVERED_DATASETS)
    def test_sum_of_logs_is_not_beaten_by_maximin(self, dataset_name: str, backend: str, seed: int) -> None:
        """No other algorithm's distribution has a higher sum of logs than nash's."""
        nash = find_distribution(dataset_name, "nash", backend, seed)
        maximin = find_distribution(dataset_name, "maximin", backend, seed)

        assert nash.sum_of_logs >= maximin.sum_of_logs - NASH_WELFARE_TOLERANCE

    @pytest.mark.parametrize("dataset_name", ORACLE_DATASETS)
    def test_sum_of_logs_is_clearly_above_maximin(self, dataset_name: str, backend: str, seed: int) -> None:
        """On the oracle datasets a maximin distribution falls measurably short of the nash optimum."""
        nash = find_distribution(dataset_name, "nash", backend, seed)
        maximin = find_distribution(dataset_name, "maximin", backend, seed)

        assert nash.sum_of_logs > maximin.sum_of_logs + 0.05


@pytest.mark.parametrize("algorithm", ["maximin", "nash", "legacy"])
@pytest.mark.parametrize("dataset_name", ["medium", "households"])
def test_run_stratification_returns_a_feasible_panel(dataset_name: str, algorithm: str, backend: str) -> None:
    """The whole selection, from settings to chosen panel, succeeds and the panel meets every quota."""
    dataset = DATASETS[dataset_name]()
    settings = dataset.settings(selection_algorithm=algorithm, solver_backend=backend, random_number_seed=1)

    success, panels, report = run_stratification(
        dataset.features, dataset.people, dataset.number_people_wanted, settings
    )

    assert success, report.as_text()
    assert len(panels) == 1
    allocation_feasible(
        panels[0], dataset.features, dataset.people, dataset.number_people_wanted, dataset.address_columns
    )
