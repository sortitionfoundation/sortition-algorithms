# ABOUTME: Nash welfare algorithm for committee generation.
# ABOUTME: Maximizes the product of selection probabilities (Nash social welfare).

from __future__ import annotations

import logging
from math import log
from typing import TYPE_CHECKING, Any

# cvxpy and numpy are imported lazily inside the functions that use them,
# so importing this module does not pull them in.
# import cvxpy as cp
# import numpy as np

if TYPE_CHECKING:
    import numpy as np

from sortition_algorithms.committee_generation.common import (
    EPS2,
    generate_initial_committees,
    ilp_results_to_committee,
    in_stable_order,
    setup_committee_generation,
)
from sortition_algorithms.committee_generation.solver import Solver, SolverSense, solver_sum
from sortition_algorithms.features import FeatureCollection
from sortition_algorithms.people import People
from sortition_algorithms.progress import ProgressReporter, coerce_reporter, phase
from sortition_algorithms.settings import DEFAULT_BACKEND
from sortition_algorithms.utils import RunReport, logger

# Tolerance for numerical comparisons
EPS_NASH = 0.1


def _define_entitlements(
    covered_agents: frozenset[str],
) -> tuple[list[str], dict[str, int]]:
    """Define entitlements mapping for agents who can be selected.

    Creates a mapping from agent IDs to indices for use in matrix operations.
    This is used by the fairness algorithms to track selection probabilities.

    Args:
        covered_agents: frozenset of agent IDs who can potentially be selected

    Returns:
        tuple of (entitlements list, contributes_to_entitlement mapping)
        - entitlements: list of agent IDs in a fixed order
        - contributes_to_entitlement: dict mapping agent_id -> index in entitlements list
    """
    entitlements = sorted(covered_agents)
    contributes_to_entitlement = {agent_id: entitlements.index(agent_id) for agent_id in covered_agents}

    return entitlements, contributes_to_entitlement


def _committees_to_matrix(
    committees: list[frozenset[str]],
    entitlements: list[str],
    contributes_to_entitlement: dict[str, int],
) -> np.ndarray:
    """Convert list of committees to a binary matrix for optimization algorithms.

    Creates a binary matrix where entry (i,j) indicates whether agent entitlements[i]
    is included in committee j. This matrix is used by fairness algorithms to optimize
    selection probabilities.

    Args:
        committees: list of committees, each committee is a frozenset of agent IDs
        entitlements: list of agent IDs in a fixed order (from _define_entitlements)
        contributes_to_entitlement: dict mapping agent_id -> index in entitlements

    Returns:
        numpy array of shape (len(entitlements), len(committees)) where entry (i,j)
        is 1 if agent entitlements[i] is in committee j, 0 otherwise
    """
    import numpy as np

    columns = []
    for committee in committees:
        column = [0 for _ in entitlements]
        for agent_id in committee:
            column[contributes_to_entitlement[agent_id]] += 1
        columns.append(np.array(column))

    return np.column_stack(columns)


def _solve_nash_welfare_optimization(
    committees: list[frozenset[str]],
    entitlements: list[str],
    contributes_to_entitlement: dict[str, int],
    start_lambdas: list[float],
    number_people_wanted: int,
    report: RunReport,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Solve the Nash welfare optimization problem for current committees.

    Args:
        committees: list of current committees
        entitlements: list of agent entitlements
        contributes_to_entitlement: mapping from agent_id to entitlement index
        start_lambdas: starting probabilities for committees
        number_people_wanted: desired committee size
        output_lines: list of output messages (modified in-place)

    Returns:
        tuple of (lambdas variable, entitled_reciprocals, differentials)
    """
    import cvxpy as cp

    lambdas = cp.Variable(len(committees))  # probability of outputting a specific committee
    lambdas.value = start_lambdas

    # A is a binary matrix, whose (i,j)th entry indicates whether agent `entitlements[i]`
    # is included in committee j
    matrix = _committees_to_matrix(committees, entitlements, contributes_to_entitlement)
    assert matrix.shape == (len(entitlements), len(committees))

    objective = cp.Maximize(cp.sum(cp.log(matrix @ lambdas)))
    constraints = [lambdas >= 0, cp.sum(lambdas) == 1]
    problem = cp.Problem(objective, constraints)

    # Try SCS solver first, fall back to ECOS if it fails
    try:
        nash_welfare = problem.solve(solver=cp.SCS, warm_start=True)
    except cp.SolverError:
        # At least the ECOS solver in cvxpy crashes sometimes (numerical instabilities?).
        # In this case, try another solver. But hope that SCS is more stable.
        report.add_message_and_log("switched_to_ecos_solver", logging.INFO)
        nash_welfare = problem.solve(solver=cp.ECOS, warm_start=True)

    scaled_welfare = nash_welfare - len(entitlements) * log(number_people_wanted / len(entitlements))
    report.add_message_and_log("scaled_nash_welfare", log_level=logging.INFO, scaled_welfare=scaled_welfare)

    assert lambdas.value.shape == (len(committees),)
    entitled_utilities = matrix.dot(lambdas.value)
    assert entitled_utilities.shape == (len(entitlements),)
    assert (entitled_utilities > EPS2).all()
    entitled_reciprocals = 1 / entitled_utilities
    assert entitled_reciprocals.shape == (len(entitlements),)
    differentials = entitled_reciprocals.dot(matrix)
    assert differentials.shape == (len(committees),)

    return lambdas, entitled_reciprocals, differentials


def _find_best_new_committee_for_nash(
    solver: Solver,
    agent_vars: dict[str, Any],
    entitled_reciprocals: np.ndarray,
    contributes_to_entitlement: dict[str, int],
    covered_agents: frozenset[str],
) -> tuple[frozenset[str], float]:
    """Find the committee that maximizes the Nash welfare objective.

    Args:
        solver: Solver for finding committees
        agent_vars: agent variables in the committee model
        entitled_reciprocals: reciprocals of current utilities
        contributes_to_entitlement: mapping from agent_id to entitlement index
        covered_agents: agents that can be included

    Returns:
        tuple of (new_committee, objective_value)
    """
    obj = solver_sum(
        entitled_reciprocals[contributes_to_entitlement[agent_id]] * agent_vars[agent_id]
        for agent_id in sorted(covered_agents)
    )
    solver.set_objective(obj, SolverSense.MAXIMIZE)
    solver.optimize()

    new_set = ilp_results_to_committee(solver, agent_vars)
    value = sum(entitled_reciprocals[contributes_to_entitlement[agent_id]] for agent_id in sorted(new_set))

    return new_set, value


def _run_nash_optimization_loop(
    solver: Solver,
    agent_vars: dict[str, Any],
    committees: list[frozenset[str]],
    entitlements: list[str],
    contributes_to_entitlement: dict[str, int],
    covered_agents: frozenset[str],
    number_people_wanted: int,
    report: RunReport,
    *,
    progress_reporter: ProgressReporter | None = None,
) -> tuple[list[frozenset[str]], list[float], RunReport]:
    """Run the main Nash welfare optimization loop.

    Args:
        solver: Solver for finding committees
        agent_vars: agent variables in the committee model
        committees: list of committees (modified in-place)
        entitlements: list of agent entitlements
        contributes_to_entitlement: mapping from agent_id to entitlement index
        covered_agents: agents that can be included
        number_people_wanted: desired committee size
        output_lines: list of output messages (modified in-place)

    Returns:
        tuple of (committees, probabilities, output_lines)
    """
    import numpy as np

    reporter = coerce_reporter(progress_reporter)
    start_lambdas = [1 / len(committees) for _ in committees]
    iteration = 0

    with phase(reporter, "nash_optimization", total=None, message="Optimizing Nash welfare distribution"):
        while True:
            iteration += 1
            # Solve Nash welfare optimization for current committees
            lambdas, entitled_reciprocals, differentials = _solve_nash_welfare_optimization(
                committees,
                entitlements,
                contributes_to_entitlement,
                start_lambdas,
                number_people_wanted,
                report,
            )

            # Find the best new committee
            new_set, value = _find_best_new_committee_for_nash(
                solver,
                agent_vars,
                entitled_reciprocals,
                contributes_to_entitlement,
                covered_agents,
            )

            reporter.update(
                iteration,
                message=f"Nash iteration {iteration}: {len(committees)} committees",
            )

            # Check convergence condition
            if value <= differentials.max() + EPS_NASH:
                probabilities = np.array(lambdas.value).clip(0, 1)
                probabilities_normalised = list(probabilities / sum(probabilities))
                return committees, probabilities_normalised, report

            # Add new committee and continue
            logger.debug(
                f"nash committee: value: {value}, max differentials: {differentials.max()}, value - max: {value - differentials.max()}"
            )
            assert new_set not in committees
            committees.append(new_set)
            # Add 0 probability for new committee
            start_lambdas = [*list(np.array(lambdas.value)), 0]


def find_distribution_nash(
    features: FeatureCollection,
    people: People,
    number_people_wanted: int,
    check_same_address_columns: list[str],
    solver_backend: str = DEFAULT_BACKEND,
    *,
    progress_reporter: ProgressReporter | None = None,
) -> tuple[list[frozenset[str]], list[float], RunReport]:
    """Find a distribution over feasible committees that maximizes the Nash welfare, i.e., the product of
    selection probabilities over all persons.

    Args:
        features: FeatureCollection with min/max quotas
        people: People object with pool members
        number_people_wanted: desired size of the panel
        check_same_address_columns: Address columns for household identification, or empty
                                    if no address checking to be done.
        solver_backend: solver backend to use - see settings.SOLVER_BACKENDS for full list

    Returns:
        tuple of (committees, probabilities, output_lines)
        - committees: list of feasible committees (frozenset of agent IDs)
        - probabilities: list of probabilities for each committee
        - output_lines: list of debug strings

    The algorithm maximizes the product of selection probabilities Πᵢ pᵢ by equivalently maximizing
    log(Πᵢ pᵢ) = Σᵢ log(pᵢ). If some person i is not included in any feasible committee, their pᵢ is 0, and
    this sum is -∞. We maximize Σᵢ log(pᵢ) where i is restricted to range over persons that can possibly be included.
    """
    report = RunReport()
    report.add_message_and_log("using_nash_algorithm", logging.INFO)
    reporter = coerce_reporter(progress_reporter)

    # Set up an ILP used for discovering new feasible committees
    solver, agent_vars = setup_committee_generation(
        features, people, number_people_wanted, check_same_address_columns, solver_backend
    )

    # Find initial committees that include every possible agent
    committee_set, covered_agents, initial_report = generate_initial_committees(
        solver, agent_vars, 2 * people.count, progress_reporter=reporter
    )
    committees = in_stable_order(committee_set)
    report.add_report(initial_report)

    # Map the covered agents to indices in a list for easier matrix representation
    entitlements, contributes_to_entitlement = _define_entitlements(covered_agents)

    # Run the main Nash welfare optimization loop
    return _run_nash_optimization_loop(
        solver,
        agent_vars,
        committees,
        entitlements,
        contributes_to_entitlement,
        covered_agents,
        number_people_wanted,
        report,
        progress_reporter=reporter,
    )
