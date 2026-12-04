# ABOUTME: Deterministic synthetic datasets for testing selection algorithms end to end.
# ABOUTME: Also provides an independent oracle for the optimal maximin and nash values, and a solver backend probe.

import importlib.util
import itertools
import os
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING

# cvxpy and numpy are slow to import, so they are imported inside the oracle functions
# that use them. That keeps collection quick when the slow tests are deselected.
if TYPE_CHECKING:
    import numpy as np

from sortition_algorithms.committee_generation.solver import (
    MIP_AVAILABLE,
    SolverSense,
    SolverStatus,
    create_solver,
)
from sortition_algorithms.features import FeatureCollection, read_in_features
from sortition_algorithms.people import People, read_in_people
from sortition_algorithms.settings import DEFAULT_ALGORITHM, DEFAULT_BACKEND, Settings

ALL_BACKENDS = ("highspy", "mip-cbc", "mip-highs", "mip-gurobi")

# A person's "type" is their complete combination of values across all features.
PersonType = tuple[str, ...]


@dataclass
class Dataset:
    features: FeatureCollection
    people: People
    number_people_wanted: int
    address_columns: list[str] = field(default_factory=list)

    def settings(
        self,
        selection_algorithm: str = DEFAULT_ALGORITHM,
        solver_backend: str = DEFAULT_BACKEND,
        random_number_seed: int = 0,
    ) -> Settings:
        return Settings(
            id_column="id",
            columns_to_keep=list(self.address_columns),
            check_same_address=bool(self.address_columns),
            check_same_address_columns=list(self.address_columns),
            selection_algorithm=selection_algorithm,
            solver_backend=solver_backend,
            random_number_seed=random_number_seed,
        )


def _build_dataset(
    quotas: dict[str, dict[str, tuple[int, int]]],
    type_counts: dict[PersonType, int],
    number_people_wanted: int,
    shared_addresses: list[tuple[int, int]] | None = None,
) -> Dataset:
    """Build a dataset from a quota table and the number of people of each type.

    People get ids p000, p001, ... in the order the types are listed. If shared_addresses
    is given, every person gets an address and each (i, j) pair of person indexes lives
    at the same address.
    """
    feature_names = list(quotas)
    feature_rows = [
        {"feature": feature_name, "value": value_name, "min": str(min_max[0]), "max": str(min_max[1])}
        for feature_name, values in quotas.items()
        for value_name, min_max in values.items()
    ]
    features, _, _ = read_in_features(["feature", "value", "min", "max"], feature_rows)

    people_rows: list[dict[str, str]] = []
    for person_type, count in type_counts.items():
        for _ in range(count):
            person_row = {"id": f"p{len(people_rows):03d}"}
            person_row.update(dict(zip(feature_names, person_type, strict=True)))
            people_rows.append(person_row)

    address_columns: list[str] = []
    if shared_addresses is not None:
        address_columns = ["address", "postcode"]
        for index, person_row in enumerate(people_rows):
            person_row["address"] = f"{index} High Street"
            person_row["postcode"] = f"AB{index} 1CD"
        for first, second in shared_addresses:
            people_rows[second]["address"] = people_rows[first]["address"]
            people_rows[second]["postcode"] = people_rows[first]["postcode"]

    dataset = Dataset(
        features=features,
        people=People([]),
        number_people_wanted=number_people_wanted,
        address_columns=address_columns,
    )
    head = ["id", *feature_names, *address_columns]
    dataset.people, _ = read_in_people(head, people_rows, features, dataset.settings())
    return dataset


SMALL_ORACLE_QUOTAS = {
    "gender": {"male": (3, 5), "female": (3, 5)},
    "age": {"young": (2, 3), "middle": (2, 4), "old": (2, 3)},
}
SMALL_ORACLE_COUNTS = (2, 9, 6, 4, 12, 3)

MEDIUM_QUOTAS = {
    "gender": {"male": (4, 6), "female": (4, 6)},
    "age": {"young": (2, 4), "middle": (3, 5), "old": (2, 4)},
    "region": {"north": (3, 5), "south": (3, 5), "east": (1, 3)},
}
MEDIUM_COUNTS = (1, 2, 1, 3, 5, 2, 6, 8, 3, 2, 3, 1, 4, 4, 2, 5, 6, 2)
MEDIUM_SHARED_ADDRESSES = [(0, 1), (10, 11), (20, 30), (40, 50), (58, 59)]


def _all_types(quotas: dict[str, dict[str, tuple[int, int]]]) -> list[PersonType]:
    return list(itertools.product(*(values.keys() for values in quotas.values())))


def small_oracle_dataset() -> Dataset:
    """36 people of 6 types (gender x age), panel of 8. Small enough for the oracle.

    The 21 middle-aged people share at most 4 seats, so the maximin value is 4/21.
    """
    type_counts = dict(zip(_all_types(SMALL_ORACLE_QUOTAS), SMALL_ORACLE_COUNTS, strict=True))
    return _build_dataset(SMALL_ORACLE_QUOTAS, type_counts, number_people_wanted=8)


def medium_dataset() -> Dataset:
    """60 people of 18 types (gender x age x region), panel of 10.

    The 30 old people share at most 4 seats, so the maximin value is at most 2/15.
    """
    type_counts = dict(zip(_all_types(MEDIUM_QUOTAS), MEDIUM_COUNTS, strict=True))
    return _build_dataset(MEDIUM_QUOTAS, type_counts, number_people_wanted=10)


def households_dataset() -> Dataset:
    """The medium dataset where everyone has an address and five pairs of people share one."""
    type_counts = dict(zip(_all_types(MEDIUM_QUOTAS), MEDIUM_COUNTS, strict=True))
    return _build_dataset(MEDIUM_QUOTAS, type_counts, number_people_wanted=10, shared_addresses=MEDIUM_SHARED_ADDRESSES)


def separating_dataset() -> Dataset:
    """19 people of 6 types (gender x age), panel of 6, where maximin and nash clearly disagree.

    The maximin value is 1/4, while the nash distribution gives its least favoured
    people a probability of about 0.2.
    """
    quotas = {
        "gender": {"male": (2, 5), "female": (0, 1)},
        "age": {"young": (1, 5), "middle": (0, 2), "old": (2, 3)},
    }
    type_counts = dict(zip(_all_types(quotas), (5, 7, 3, 2, 1, 1), strict=True))
    return _build_dataset(quotas, type_counts, number_people_wanted=6)


UNCOVERABLE_PERSON = "p009"


def uncoverable_dataset() -> Dataset:
    """10 people, panel of 4, where the last person (UNCOVERABLE_PERSON) fits no feasible panel.

    A panel needs exactly one "a" and one "x". The last person is (a, y), so choosing them
    would need a (b, x) person to supply the "x", and there is none.
    """
    quotas = {
        "role": {"a": (1, 1), "b": (3, 3)},
        "club": {"x": (1, 1), "y": (3, 3)},
    }
    type_counts = {("a", "x"): 3, ("b", "y"): 6, ("a", "y"): 1}
    return _build_dataset(quotas, type_counts, number_people_wanted=4)


def person_types(dataset: Dataset) -> dict[str, PersonType]:
    """Map each person id to their type."""
    feature_names = list(dataset.features.keys())
    return {
        person_id: tuple(dataset.people.get_person_dict(person_id)[feature_name] for feature_name in feature_names)
        for person_id in dataset.people
    }


def smallest_quota_ratio(dataset: Dataset) -> float:
    """The smallest (quota maximum / number of people with that feature value).

    The people sharing a feature value share at most its maximum number of seats,
    so no distribution can give all of them more than this.
    """
    return min(
        min_max.max / dataset.people.count_feature_value(feature_name, value_name)
        for feature_name, values in dataset.features.items()
        for value_name, min_max in values.items()
    )


def _feasible_compositions(dataset: Dataset) -> tuple[list[PersonType], "np.ndarray", "np.ndarray"]:
    """Enumerate every way to fill the panel with a number of people of each type.

    Returns the types, the number of people of each type in the pool, and a matrix with
    one row per type and one column per feasible composition.
    """
    import numpy as np

    assert not dataset.address_columns, "the oracle does not understand households"
    feature_names = list(dataset.features.keys())
    pool_counts = Counter(person_types(dataset).values())
    types = sorted(pool_counts)

    def within_quotas(composition: tuple[int, ...]) -> bool:
        for feature_index, feature_name in enumerate(feature_names):
            for value_name, min_max in dataset.features[feature_name].items():
                seats = sum(
                    count
                    for person_type, count in zip(types, composition, strict=True)
                    if person_type[feature_index] == value_name
                )
                if not min_max.min <= seats <= min_max.max:
                    return False
        return True

    compositions = [
        composition
        for composition in itertools.product(*(range(pool_counts[person_type] + 1) for person_type in types))
        if sum(composition) == dataset.number_people_wanted and within_quotas(composition)
    ]
    assert compositions, "no feasible composition"
    return types, np.array([pool_counts[t] for t in types], dtype=float), np.array(compositions, dtype=float).T


def oracle_maximin(dataset: Dataset) -> float:
    """The largest achievable minimum selection probability, computed without the library's algorithms."""
    import cvxpy as cp

    _, pool_counts, compositions = _feasible_compositions(dataset)
    type_probabilities = compositions / pool_counts[:, None]
    weights = cp.Variable(compositions.shape[1], nonneg=True)
    lowest = cp.Variable()
    problem = cp.Problem(cp.Maximize(lowest), [cp.sum(weights) == 1, type_probabilities @ weights >= lowest])
    problem.solve(solver=cp.HIGHS)
    return float(problem.value)


def oracle_nash(dataset: Dataset) -> tuple[float, dict[PersonType, float]]:
    """The largest achievable sum of log selection probabilities, and each type's probability at that optimum."""
    import cvxpy as cp

    types, pool_counts, compositions = _feasible_compositions(dataset)
    type_probabilities = compositions / pool_counts[:, None]
    weights = cp.Variable(compositions.shape[1], nonneg=True)
    problem = cp.Problem(
        cp.Maximize(pool_counts @ cp.log(type_probabilities @ weights)),
        [cp.sum(weights) == 1],
    )
    problem.solve(solver=cp.SCS, eps=1e-7)
    probabilities = type_probabilities @ weights.value
    return float(problem.value), dict(zip(types, (float(p) for p in probabilities), strict=True))


def _backend_library_present(backend: str) -> bool:
    if backend == "highspy":
        return True
    if not MIP_AVAILABLE:
        return False
    if backend == "mip-highs":
        return importlib.util.find_spec("highsbox") is not None or "PMIP_HIGHS_LIBRARY" in os.environ
    if backend == "mip-gurobi":
        return importlib.util.find_spec("gurobipy") is not None or "GUROBI_HOME" in os.environ
    return True


@cache
def backend_is_usable(backend: str) -> bool:
    """Whether a solver backend can actually solve a problem on this machine.

    Being importable is not enough: the solver library or its licence can still be missing.
    """
    if not _backend_library_present(backend):
        return False
    try:
        solver = create_solver(backend=backend, seed=1, time_limit=10.0)
        var = solver.add_binary_var()
        solver.set_objective(var, SolverSense.MAXIMIZE)
        return solver.optimize() == SolverStatus.OPTIMAL
    # solvers raise all sorts of exceptions when their library or licence is missing
    except Exception:
        return False
