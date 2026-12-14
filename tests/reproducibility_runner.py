# ABOUTME: Runs a seeded selection on the medium synthetic dataset and reports the panels chosen.
# ABOUTME: Run as a module in a fresh process by the reproducibility tests, or with the golden command to print expected panels.

import argparse
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from pprint import pformat

from sortition_algorithms.core import run_stratification
from tests.synthetic_data import medium_dataset

GOLDEN_SEEDS = (1, 2, 3)
GOLDEN_ALGORITHMS = ("legacy", "maximin", "nash")
# The legacy algorithm does not use a solver, so its golden panels are only recorded under this backend.
LEGACY_BACKEND = "highspy"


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


def linux_cpu_model(cpuinfo: Path = Path("/proc/cpuinfo")) -> str | None:
    """The CPU model name from Linux's /proc/cpuinfo, or None if it cannot be read.

    ARM CPUs have no "model name" line, so for them this gives the implementer and part
    codes instead, which identify the CPU design (lscpu translates them into names).
    """
    try:
        lines = cpuinfo.read_text().splitlines()
    except OSError:
        return None
    fields: dict[str, str] = {}
    for line in lines:
        key, _, value = line.partition(":")
        # setdefault keeps the first processor's values
        fields.setdefault(key.strip(), value.strip())
    if fields.get("model name"):
        return fields["model name"]
    if fields.get("CPU implementer") and fields.get("CPU part"):
        return f"ARM CPU implementer {fields['CPU implementer']} part {fields['CPU part']}"
    return None


def macos_cpu_model() -> str | None:
    """The CPU model name from macOS's sysctl, such as "Apple M2", or None if it cannot be read."""
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def windows_cpu_model() -> str | None:
    """The CPU model name from the Windows registry, or None if it cannot be read."""
    if sys.platform != "win32":
        return None
    # winreg only exists on Windows
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    except OSError:
        return None
    return str(name).strip() or None


def cpu_model() -> str:
    """The CPU's model name, as precisely as this operating system reports it."""
    lookups = {"Linux": linux_cpu_model, "Darwin": macos_cpu_model, "Windows": windows_cpu_model}
    lookup = lookups.get(platform.system())
    model = lookup() if lookup else None
    # platform.processor() is vaguer, e.g. "arm" on macOS, and can be empty on Linux
    return model or platform.processor() or "unknown CPU"


def describe_platform() -> str:
    """The operating system, architecture and CPU, which can all change the panels a seed selects."""
    return f"{platform.system()} {platform.machine()}, {cpu_model()}"


def golden_panels(backend: str) -> dict[tuple[str, str], dict[int, list[str]]]:
    return {
        (algorithm, backend): {seed: select_panels(algorithm, backend, seed)[0] for seed in GOLDEN_SEEDS}
        for algorithm in GOLDEN_ALGORITHMS
        if algorithm != "legacy" or backend == LEGACY_BACKEND
    }


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m tests.reproducibility_runner",
        description="Run seeded selections on the medium synthetic dataset.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    select = subparsers.add_parser("select", help="run one seeded selection and write the panels to a JSON file")
    select.add_argument("algorithm", choices=GOLDEN_ALGORITHMS)
    select.add_argument("backend", help="solver backend, e.g. highspy or mip-cbc")
    select.add_argument("seed", type=int, help="random number seed for the selection")
    select.add_argument("output_path", type=Path, help="file to write the selected panels to, as JSON")

    golden = subparsers.add_parser(
        "golden", help="print the panels to add to GOLDEN_PANELS, and the platform they came from"
    )
    golden.add_argument("backend", nargs="?", default=LEGACY_BACKEND, help="solver backend (default: %(default)s)")

    return parser.parse_args(args)


def main(args: list[str]) -> None:
    options = parse_args(args)
    logging.disable(logging.CRITICAL)
    if options.command == "golden":
        sys.stdout.write(f"# seen on: {describe_platform()}\n")
        sys.stdout.write(pformat(golden_panels(options.backend), width=100, compact=True) + "\n")
        return
    panels = select_panels(options.algorithm, options.backend, options.seed)
    options.output_path.write_text(json.dumps(panels))


if __name__ == "__main__":
    main(sys.argv[1:])
