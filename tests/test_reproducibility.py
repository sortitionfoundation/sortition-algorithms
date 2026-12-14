# ABOUTME: Tests that a random seed makes a selection reproducible, within a process and across processes.
# ABOUTME: Covers the legacy, maximin and nash algorithms on every solver backend usable on this machine.

import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import ClassVar, NamedTuple

import pytest

from sortition_algorithms.utils import GenRandom, GenSecrets, random_provider, set_random_provider
from tests.conftest import GOLDEN_MATCHES
from tests.reproducibility_runner import (
    GOLDEN_SEEDS,
    cpu_model,
    describe_platform,
    linux_cpu_model,
    macos_cpu_model,
    select_panels,
    windows_cpu_model,
)
from tests.synthetic_data import ALL_BACKENDS, backend_is_usable

REPO_ROOT = Path(__file__).parent.parent

# The legacy algorithm does not use a solver, so it is only run once.
ALGORITHM_BACKENDS = [
    ("legacy", "highspy"),
    *((algorithm, backend) for algorithm in ("maximin", "nash") for backend in ALL_BACKENDS),
]

# The platforms where the variants below have been seen.
GITHUB_LINUX_AMD = "Linux x86_64, AMD EPYC 7763, 9V45 and 9V74 (GitHub Actions)"
GITHUB_LINUX_INTEL = "Linux x86_64, Intel Xeon 6973P-C and 6975P-C, and Xeon Platinum 8573C (GitHub Actions)"
# ARM Linux's cpuinfo has no model name; implementer 0x41 part 0xd49 is what lscpu calls Neoverse-N2
GITHUB_LINUX_ARM = "Linux aarch64, Arm Neoverse-N2 (CPU implementer 0x41 part 0xd49) (GitHub Actions)"
GITHUB_APPLE = "Darwin arm64, Apple M1 and M2 Pro (Virtual) (GitHub Actions)"
# the Windows runners split by CPU, not by vendor: the EPYC 7763 is the only one without AVX-512
GITHUB_WINDOWS_ZEN3 = "Windows AMD64, AMD EPYC 7763 (GitHub Actions)"
GITHUB_WINDOWS_AVX512 = (
    "Windows AMD64, AMD EPYC 9V45 and 9V74, and Intel Xeon Platinum 8370C and 8573C (GitHub Actions)"
)
LOCAL_RYZEN = "Linux x86_64, AMD Ryzen 7 Pro 7735U"


class GoldenVariant(NamedTuple):
    """The panels every golden seed selects on some platforms, and the platforms they have been seen on."""

    seen_on: tuple[str, ...]
    panels: dict[int, list[str]]


# The panels each seed selects from the medium synthetic dataset.
#
# This is a tripwire, not a specification. The values depend on how the solver libraries
# break ties, so upgrading highspy, cvxpy, scs or numpy can legitimately change them, as
# can any change to the order in which the algorithms build their models. If that happens,
# and the other tests in this file still pass, regenerate with:
#
#     uv run python -m tests.reproducibility_runner golden [backend]
#
# The same seed can also select a different panel on a different CPU or operating system,
# because the solvers' floating point arithmetic can break near-ties differently. So each
# entry is a list of variants. A run passes if it matches any one variant for every seed;
# the variants and their seen_on platforms record which differences in platform change the
# result. The end of the test output says which variant matched on this platform, so keep
# seen_on up to date from CI runs. When the test fails on a new platform, it reports the
# platform and the panels it gave, so a new variant can be added.
#
# Backends with no entry here are reported as expected failures, showing the panels they gave.
GOLDEN_PANELS: dict[tuple[str, str], list[GoldenVariant]] = {
    ("legacy", "highspy"): [
        GoldenVariant(
            seen_on=(
                GITHUB_LINUX_AMD,
                GITHUB_LINUX_INTEL,
                GITHUB_LINUX_ARM,
                GITHUB_WINDOWS_ZEN3,
                GITHUB_WINDOWS_AVX512,
                GITHUB_APPLE,
                LOCAL_RYZEN,
            ),
            panels={
                1: ["p000", "p001", "p004", "p017", "p027", "p031", "p036", "p042", "p043", "p051"],
                2: ["p000", "p002", "p007", "p015", "p016", "p024", "p032", "p038", "p042", "p059"],
                3: ["p000", "p002", "p018", "p022", "p029", "p034", "p035", "p038", "p043", "p046"],
            },
        ),
    ],
    ("maximin", "highspy"): [
        GoldenVariant(
            seen_on=(
                GITHUB_LINUX_AMD,
                GITHUB_LINUX_INTEL,
                GITHUB_WINDOWS_ZEN3,
                GITHUB_WINDOWS_AVX512,
                LOCAL_RYZEN,
            ),
            panels={
                1: ["p000", "p013", "p023", "p025", "p027", "p031", "p039", "p040", "p042", "p057"],
                2: ["p002", "p004", "p008", "p016", "p028", "p035", "p040", "p042", "p051", "p052"],
                3: ["p000", "p010", "p016", "p021", "p033", "p040", "p041", "p045", "p051", "p052"],
            },
        ),
        # the ARM64 variant: differs from the x86_64 variant only for seed 2
        GoldenVariant(
            seen_on=(GITHUB_APPLE, GITHUB_LINUX_ARM),
            panels={
                1: ["p000", "p013", "p023", "p025", "p027", "p031", "p039", "p040", "p042", "p057"],
                2: ["p002", "p004", "p008", "p026", "p029", "p030", "p035", "p040", "p042", "p049"],
                3: ["p000", "p010", "p016", "p021", "p033", "p040", "p041", "p045", "p051", "p052"],
            },
        ),
    ],
    ("nash", "highspy"): [
        GoldenVariant(
            seen_on=(GITHUB_LINUX_AMD, GITHUB_LINUX_ARM, GITHUB_WINDOWS_ZEN3, LOCAL_RYZEN),
            panels={
                1: ["p000", "p004", "p013", "p019", "p021", "p028", "p035", "p040", "p042", "p051"],
                2: ["p005", "p006", "p013", "p022", "p023", "p025", "p031", "p034", "p043", "p047"],
                3: ["p006", "p009", "p013", "p026", "p032", "p034", "p037", "p048", "p052", "p056"],
            },
        ),
        # differs from the first variant only for seed 3
        GoldenVariant(
            seen_on=(GITHUB_LINUX_INTEL,),
            panels={
                1: ["p000", "p004", "p013", "p019", "p021", "p028", "p035", "p040", "p042", "p051"],
                2: ["p005", "p006", "p013", "p022", "p023", "p025", "p031", "p034", "p043", "p047"],
                3: ["p008", "p010", "p012", "p015", "p031", "p033", "p045", "p049", "p052", "p056"],
            },
        ),
        # differs from the first variant for seeds 1 and 2, and from the second for every seed
        GoldenVariant(
            seen_on=(GITHUB_APPLE,),
            panels={
                1: ["p004", "p009", "p012", "p020", "p023", "p031", "p034", "p043", "p047", "p058"],
                2: ["p005", "p011", "p013", "p027", "p029", "p031", "p034", "p043", "p049", "p057"],
                3: ["p006", "p009", "p013", "p026", "p032", "p034", "p037", "p048", "p052", "p056"],
            },
        ),
        # seed 1 matches the first two variants, seed 3 matches the second, and seed 2 matches none
        GoldenVariant(
            seen_on=(GITHUB_WINDOWS_AVX512,),
            panels={
                1: ["p000", "p004", "p013", "p019", "p021", "p028", "p035", "p040", "p042", "p051"],
                2: ["p005", "p006", "p013", "p027", "p028", "p029", "p031", "p034", "p043", "p057"],
                3: ["p008", "p010", "p012", "p015", "p031", "p033", "p045", "p049", "p052", "p056"],
            },
        ),
    ],
}


def describe_golden_match(
    algorithm: str, backend: str, actual: dict[int, list[str]], variants: list[GoldenVariant]
) -> str:
    """One line saying which recorded variant, if any, these panels match, and on what platform."""
    for number, variant in enumerate(variants, start=1):
        if actual == variant.panels:
            match = f"variant {number} of {len(variants)} (seen on: {'; '.join(variant.seen_on)})"
            break
    else:
        match = f"none of its {len(variants)} variants"
    return f"{algorithm} on {backend} matched {match}, on {describe_platform()}"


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

    def test_seed_gives_expected_panel(
        self, algorithm_and_backend: tuple[str, str], record_golden_match: Callable[[str], None]
    ) -> None:
        """The seeds select one of the variants recorded in GOLDEN_PANELS - see the comment there if this fails."""
        algorithm, backend = algorithm_and_backend

        actual = {seed: first_selection(algorithm, backend, seed) for seed in GOLDEN_SEEDS}

        if (algorithm, backend) not in GOLDEN_PANELS:
            pytest.xfail(
                f"no golden panels recorded for {algorithm} on {backend}; "
                f"this run on {describe_platform()} gave {actual}"
            )
        variants = GOLDEN_PANELS[algorithm, backend]
        record_golden_match(describe_golden_match(algorithm, backend, actual, variants))
        assert actual in [variant.panels for variant in variants], (
            f"{algorithm} on {backend} matched none of its {len(variants)} recorded variants; "
            f"this run on {describe_platform()} gave {actual}"
        )

    @pytest.mark.parametrize("algorithm", ["maximin", "nash"])
    def test_same_seed_gives_same_list_of_panels(self, algorithm: str, backend: str) -> None:
        """Asking for several panels at once is just as reproducible as asking for one."""
        first = select_panels(algorithm, backend, seed=1, number_selections=5)
        second = select_panels(algorithm, backend, seed=1, number_selections=5)

        assert len(first) == 5
        assert first == second


class TestGoldenPanels:
    @pytest.mark.parametrize("key", list(GOLDEN_PANELS), ids=lambda key: f"{key[0]}-{key[1]}")
    def test_every_variant_covers_every_seed(self, key: tuple[str, str]) -> None:
        """A variant is a whole set of results from one platform, so it records a panel for each seed."""
        for variant in GOLDEN_PANELS[key]:
            assert set(variant.panels) == set(GOLDEN_SEEDS)
            assert variant.seen_on

    @pytest.mark.parametrize("key", list(GOLDEN_PANELS), ids=lambda key: f"{key[0]}-{key[1]}")
    def test_variants_are_distinct(self, key: tuple[str, str]) -> None:
        """Two identical variants should be one variant seen on more platforms."""
        panels = [variant.panels for variant in GOLDEN_PANELS[key]]

        assert all(panels[i] != panels[j] for i in range(len(panels)) for j in range(i + 1, len(panels)))


class TestGoldenMatchReport:
    VARIANTS: ClassVar[list[GoldenVariant]] = [
        GoldenVariant(seen_on=("platform A",), panels={1: ["p001"]}),
        GoldenVariant(seen_on=("platform B", "platform C"), panels={1: ["p002"]}),
    ]

    def test_names_the_matching_variant_and_where_it_was_seen(self) -> None:
        line = describe_golden_match("nash", "highspy", {1: ["p002"]}, self.VARIANTS)

        assert line == (
            f"nash on highspy matched variant 2 of 2 (seen on: platform B; platform C), on {describe_platform()}"
        )

    def test_says_when_no_variant_matches(self) -> None:
        line = describe_golden_match("nash", "highspy", {1: ["p003"]}, self.VARIANTS)

        assert line == f"nash on highspy matched none of its 2 variants, on {describe_platform()}"

    def test_recorded_lines_are_stored_for_the_summary(
        self, record_golden_match: Callable[[str], None], pytestconfig: pytest.Config
    ) -> None:
        record_golden_match("a line for the summary")
        try:
            assert "a line for the summary" in pytestconfig.stash[GOLDEN_MATCHES]
        finally:
            # keep the real summary for this run free of the test's line
            pytestconfig.stash[GOLDEN_MATCHES].remove("a line for the summary")

    @pytest.mark.slow
    def test_summary_section_appears_when_the_tests_pass(self) -> None:
        """A run of the golden panel test prints which variant matched, even though it passed."""
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/test_reproducibility.py",
                "-k",
                "test_seed_gives_expected_panel and legacy",
                "-p",
                "no:cacheprovider",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert "golden panel variants" in result.stdout
        assert f"legacy on highspy matched variant 1 of 1 (seen on: {GITHUB_LINUX_AMD}" in result.stdout
        assert describe_platform() in result.stdout


class TestDescribePlatform:
    def test_names_the_operating_system_and_architecture(self) -> None:
        description = describe_platform()

        assert description.startswith(f"{platform.system()} {platform.machine()}, ")

    def test_names_the_cpu(self) -> None:
        assert cpu_model()
        assert describe_platform().endswith(cpu_model())


class TestCpuModel:
    def test_reads_model_name_from_linux_cpuinfo(self, tmp_path: Path) -> None:
        cpuinfo = tmp_path / "cpuinfo"
        cpuinfo.write_text(
            "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) 6973P-C\nflags\t\t: fpu\n"
        )

        assert linux_cpu_model(cpuinfo) == "Intel(R) Xeon(R) 6973P-C"

    def test_reads_implementer_and_part_from_arm_linux_cpuinfo(self, tmp_path: Path) -> None:
        """ARM Linux's cpuinfo has no "model name" line, but the implementer and part identify the CPU."""
        cpuinfo = tmp_path / "cpuinfo"
        cpuinfo.write_text(
            "processor\t: 0\nBogoMIPS\t: 2000.00\nCPU implementer\t: 0x41\nCPU part\t: 0xd4f\n\n"
            "processor\t: 1\nBogoMIPS\t: 2000.00\nCPU implementer\t: 0x41\nCPU part\t: 0xd4f\n"
        )

        assert linux_cpu_model(cpuinfo) == "ARM CPU implementer 0x41 part 0xd4f"

    def test_linux_cpuinfo_without_model_name_or_part_gives_none(self, tmp_path: Path) -> None:
        cpuinfo = tmp_path / "cpuinfo"
        cpuinfo.write_text("processor\t: 0\nBogoMIPS\t: 48.00\nCPU implementer\t: 0x41\n")

        assert linux_cpu_model(cpuinfo) is None

    def test_reads_model_name_from_the_first_processor(self, tmp_path: Path) -> None:
        cpuinfo = tmp_path / "cpuinfo"
        cpuinfo.write_text("processor\t: 0\nmodel name\t: First CPU\n\nprocessor\t: 1\nmodel name\t: Second CPU\n")

        assert linux_cpu_model(cpuinfo) == "First CPU"

    def test_missing_linux_cpuinfo_gives_none(self, tmp_path: Path) -> None:
        assert linux_cpu_model(tmp_path / "does-not-exist") is None

    @pytest.mark.skipif(sys.platform != "darwin", reason="sysctl's CPU brand string only exists on macOS")
    def test_reads_model_name_on_macos(self) -> None:
        assert macos_cpu_model()

    @pytest.mark.skipif(sys.platform == "darwin", reason="tests the result on other operating systems")
    def test_macos_lookup_gives_none_elsewhere(self) -> None:
        assert macos_cpu_model() is None

    @pytest.mark.skipif(sys.platform != "win32", reason="the registry only exists on Windows")
    def test_reads_model_name_on_windows(self) -> None:
        assert windows_cpu_model()

    @pytest.mark.skipif(sys.platform == "win32", reason="tests the result on other operating systems")
    def test_windows_lookup_gives_none_elsewhere(self) -> None:
        assert windows_cpu_model() is None

    def test_unknown_operating_system_falls_back_to_platform_processor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Plan9")
        monkeypatch.setattr(platform, "processor", lambda: "arm")

        assert cpu_model() == "arm"

    def test_no_information_at_all_gives_unknown_cpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Plan9")
        monkeypatch.setattr(platform, "processor", lambda: "")

        assert cpu_model() == "unknown CPU"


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
