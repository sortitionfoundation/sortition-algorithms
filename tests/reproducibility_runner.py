# ABOUTME: Runs a seeded selection on the medium synthetic dataset and reports the panels chosen.
# ABOUTME: Run as a module in a fresh process by the reproducibility tests, or with --golden to print expected panels.

import json
import logging
import sys
from pathlib import Path
from pprint import pformat

from sortition_algorithms.core import run_stratification
from tests.synthetic_data import medium_dataset

GOLDEN_SEEDS = (1, 2, 3)
GOLDEN_ALGORITHMS = ("legacy", "maximin", "nash")


def select_panels(algorithm: str, backend: str, seed: int, number_selections: int = 1) -> list[list[str]]:
    """Run a whole seeded selection and return each panel as a sorted list of person ids."""
    dataset = medium_dataset()
    settings = dataset.settings(selection_algorithm=algorithm, solver_backend=backend, random_number_seed=seed)
    success, panels, report = run_stratification(
        dataset.features,
        dataset.people,
        dataset.number_people_wanted,
        settings,
        number_selections=number_selections,
    )
    assert success, report.as_text()
    return [sorted(panel) for panel in panels]


def golden_panels(backend: str) -> dict[tuple[str, str], dict[int, list[str]]]:
    return {
        (algorithm, backend): {seed: select_panels(algorithm, backend, seed)[0] for seed in GOLDEN_SEEDS}
        for algorithm in GOLDEN_ALGORITHMS
    }


def main(args: list[str]) -> None:
    logging.disable(logging.CRITICAL)
    if args[0] == "--golden":
        backend = args[1] if len(args) > 1 else "highspy"
        sys.stdout.write(pformat(golden_panels(backend), width=100, compact=True) + "\n")
        return
    algorithm, backend, seed, output_path = args
    Path(output_path).write_text(json.dumps(select_panels(algorithm, backend, int(seed))))


if __name__ == "__main__":
    main(sys.argv[1:])
