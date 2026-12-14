# Benchmarking

The sortition-algorithms package includes profiling tools for measuring solver performance across different backends and algorithms.

## Solver Backends

The library supports two solver backends:

| Backend   | Package  | Description                                     |
| --------- | -------- | ----------------------------------------------- |
| `highspy` | Built-in | HiGHS solver via highspy (default, recommended) |
| `mip`     | Optional | python-mip package (`pip install mip`)          |

Configure the backend in your settings:

```toml
# settings.toml
solver_backend = "highspy"  # or "mip"
```

Or programmatically:

```python
from sortition_algorithms.settings import Settings

settings = Settings(
    id_column="id",
    columns_to_keep=["name"],
    solver_backend="highspy",  # or "mip"
)
```

## Running Benchmarks

The benchmarking tools are located in the `benchmarks/` directory of the repository.

### Quick Start

```bash
# Clone the repository
git clone https://github.com/sortitionfoundation/sortition-algorithms
cd sortition-algorithms

# Run basic profiling
uv run python -m benchmarks.profile_solvers

# Compare backends (requires mip package)
uv run python -m benchmarks.profile_solvers --backends highspy mip

# Profile specific algorithms
uv run python -m benchmarks.profile_solvers --algorithms maximin nash diversimax
```

### Profiling Options

| Option           | Default                   | Description                                       |
| ---------------- | ------------------------- | ------------------------------------------------- |
| `--backends`     | `highspy`                 | Solver backends to test                           |
| `--algorithms`   | `maximin nash diversimax` | Algorithms to profile                             |
| `--sizes`        | `150`                     | Pool sizes to test (ignored with `--people-csv`)  |
| `--panel-size`   | auto (~15%)               | Panel size to select                              |
| `--runs`         | `3`                       | Runs per configuration                            |
| `--seed`         | `42`                      | Random seed for reproducibility                   |
| `--people-csv`   | -                         | Path to existing people CSV                       |
| `--features-csv` | -                         | Path to existing features CSV                     |
| `--settings`     | -                         | Path to settings TOML file                        |

### Using Existing Datasets

You can benchmark with your own datasets:

```bash
uv run python -m benchmarks.profile_solvers \
    --people-csv data/candidates.csv \
    --features-csv data/features.csv \
    --settings data/settings.toml \
    --panel-size 30 \
    --backends highspy mip
```

All three options (`--people-csv`, `--features-csv`, `--settings`) must be provided together.

### Example Output

```
Sortition Algorithm Solver Profiling
========================================
Backends: ['highspy']
Algorithms: ['maximin', 'nash', 'diversimax']
Pool sizes: [150]
Panel size: 22
Runs per config: 3

============================================================
Loading fixtures for 150 people...
Loaded 150 people with 4 features

  Profiling maximin with highspy backend...
    Run 1: 2.716s, 0.5MB - OK
    Run 2: 2.698s, 0.5MB - OK
    Run 3: 2.721s, 0.5MB - OK

================================================================================
PROFILING SUMMARY
================================================================================

Backend    Algorithm    People   Runs   Mean Time    Max Memory
----------------------------------------------------------------------
highspy    maximin      150      3      2.712s       0.5MB
highspy    nash         150      3      1.234s       0.4MB
highspy    diversimax   150      3      0.567s       0.3MB
```

## Memory Profiling with Memray

For detailed memory analysis, use memray:

```bash
# Run memray profiling (generates .bin file)
uv run memray run -m benchmarks.memray_profile

# Generate flamegraph
uv run memray flamegraph memray-*.bin -o benchmarks/results/flamegraph.html

# View summary
uv run memray summary memray-*.bin
```

Configure via environment variables:

```bash
PROFILE_BACKEND=mip uv run memray run -m benchmarks.memray_profile
PROFILE_ALGORITHM=nash uv run memray run -m benchmarks.memray_profile
PROFILE_SIZE=500 uv run memray run -m benchmarks.memray_profile
```

## Scaling Tests

Generate larger test fixtures for stress testing:

```bash
# Profile with larger pool sizes
uv run python -m benchmarks.profile_solvers --sizes 150 500 1000
```

The fixture generator scales the demographic distributions proportionally while maintaining similar constraint ratios.

## Anonymizing Data for Sharing

If you want to share benchmark data without exposing sensitive information, use the anonymize script:

```bash
uv run python -m benchmarks.anonymize_data \
    --people data/candidates.csv \
    --features data/features.csv \
    --settings data/settings.toml \
    --output-dir anonymized/
```

This creates anonymized versions of your files that:

- Remove all personal information (names, emails, addresses)
- Rename columns to generic names (`feature1`, `feature2`, etc.)
- Rename values to generic names (`f1value1`, `f1value2`, etc.)
- Preserve duplicate address detection (same addresses stay same, ignoring case and surrounding whitespace, as the selection does)
- Maintain identical feature distributions for benchmarking

The output includes:
- `people.csv` - Anonymized people data
- `already_selected.csv` - Anonymized already selected people (only with `--already-selected`)
- `features.csv` - Features with renamed values
- `settings.toml` - Updated settings with new column names

### Already selected people

To benchmark a run that uses `--already-selected-csv`, pass the already selected file too:

```bash
uv run python -m benchmarks.anonymize_data \
    --people data/candidates.csv \
    --already-selected data/already_selected.csv \
    --features data/features.csv \
    --settings data/settings.toml \
    --output-dir anonymized/
```

Both people files are anonymized with the same mappings, so:

- `already_selected.csv` has the same columns as `people.csv` (feature columns missing from the input are left blank)
- an address in the already selected file still matches the same address in the people file
- a person in both files gets the same anonymized ID

You can then run the selection on the anonymized files:

```bash
uv run sortition csv \
    --settings anonymized/settings.toml \
    --features-csv anonymized/features.csv \
    --people-csv anonymized/people.csv \
    --already-selected-csv anonymized/already_selected.csv \
    --selected-csv selected.csv \
    --remaining-csv remaining.csv \
    --number-wanted 30
```

## Metrics Collected

| Metric               | Tool                  | Description                         |
| -------------------- | --------------------- | ----------------------------------- |
| Elapsed time         | `time.perf_counter()` | Wall-clock time for the algorithm   |
| Peak memory          | `tracemalloc`         | Maximum heap usage during execution |
| Detailed allocations | `memray`              | Memory allocation flamegraph        |

## Output Files

Results are saved to `benchmarks/results/`:

- `profile_results_TIMESTAMP.csv` - Raw timing/memory data for each run
- `profile_summary_TIMESTAMP.json` - Aggregated statistics

## Choosing a Backend

**Use `highspy` (default) when:**

- You want the best out-of-box experience
- You need consistent cross-platform behaviour
- You're deploying to production

**Consider `mip` when:**

- You have an existing python-mip installation
- You need specific CBC solver features
- You're comparing solver implementations

Each backend gives reproducible results for a given random seed, but the two backends select different panels from the same seed, so a selection can only be reproduced using the backend that made it, and for `nash` possibly only on the same kind of CPU - see [Randomness and Reproducibility](#randomness-and-reproducibility).

## Randomness and Reproducibility

With a random seed set, a selection should be repeatable: anyone with the seed and the other inputs (see [Random Seeds](concepts.md#random-seeds)) can run it again and check they get the same panel. This section records what we have found can break that, and how the tests track it.

### How it is tested

`tests/test_reproducibility.py` checks that:

- the same seed gives the same panel twice in one process, and in two fresh processes with different `PYTHONHASHSEED` values (which changes the iteration order of sets of strings)
- different seeds give different panels
- seeds 1, 2 and 3 select known "golden" panels from a synthetic dataset, for `legacy`, `maximin` and `nash` on `highspy`

The golden panels are stored as a list of **variants** for each algorithm and backend. A variant is the set of panels every seed selected on some platform, along with a note of the platforms it has been seen on. A run passes if it matches any one variant. Whether it passes or fails, the end of the pytest output has a "golden panel variants" section saying which variant each algorithm matched and on what platform, so passing CI runs also show which platforms give which variant. When it matches none, the failure reports the operating system, architecture and CPU model along with the panels it got, so a new variant can be recorded. To print the panels for the current machine:

```bash
uv run python -m tests.reproducibility_runner golden [backend]
```

The number of variants is a measure of how reproducible each algorithm is in practice. One variant means it has given the same answer on every platform tried. Each extra variant marks something else that must be recorded to reproduce a selection exactly.

### Findings so far

| Algorithm / backend | Variants | What changes the panel                                    |
| ------------------- | -------- | --------------------------------------------------------- |
| `legacy`            | 1        | nothing seen                                              |
| `maximin`/`highspy` | 2        | x86_64 against ARM64 (seed 2)                             |
| `nash`/`highspy`    | 4        | Linux AMD and ARM, Linux Intel, Windows AVX-512 and macOS |

Platforms tried:

- GitHub Actions `ubuntu-latest` runners (Linux x86_64): AMD EPYC 7763 (Zen 3), 9V74 (Zen 4) and 9V45 (Zen 5), and Intel Xeon 6973P-C and 6975P-C (Granite Rapids) and Xeon Platinum 8573C (Emerald Rapids)
- GitHub Actions `ubuntu-24.04-arm` runners (Linux aarch64): Arm Neoverse-N2
- GitHub Actions `macos-latest` runners (macOS arm64): Apple M1 and M2 Pro (Virtual)
- GitHub Actions `windows-latest` runners (Windows Server 2025, x86_64): AMD EPYC 7763, 9V45 and 9V74, and Intel Xeon Platinum 8370C (Ice Lake) and 8573C (Emerald Rapids)
- a laptop running Linux on an AMD Ryzen 7 Pro 7735U

On the Intel runners, `nash` with `highspy` selected a different panel for seed 3, the same different panel every time. The Python version (3.12, 3.13, 3.14), installed packages, OS image and memory were identical, and seeds 1 and 2 agreed. Across 12 CI jobs, every Intel job gave the second variant and every AMD job gave the first. A later Linux job on an Intel Xeon Platinum 8573C (Emerald Rapids) also gave the second variant.

The AMD Zen 4 and Zen 5 runners have AVX-512 just like the Intel runners, and use the same OpenBLAS kernel, so AVX-512 on its own does not explain the difference. The Intel CPUs are the only ones with the newer `AVX512_SPR` and AMX extensions, and the only Intel CPUs tried. We have not yet found which library makes the different choice (highspy, or numpy/OpenBLAS beneath it).

On Apple Silicon, compared with the AMD variant, `maximin` selected a different panel for seed 2, and `nash` for seeds 1 and 2, while its seed 3 panel matched AMD rather than Intel. So the variants are not a simple progression: each platform breaks a different set of near-ties. All three Python versions, and both the M1 and M2 Pro, gave identical panels on Apple Silicon.

On Windows, the runners split by CPU. The AMD EPYC 9V45 and 9V74 and the Intel Xeon Platinum 8370C and 8573C, which all have AVX-512, gave the same `nash` panels as each other: seed 1 matched the Linux AMD and Intel variants, seed 3 matched the Linux Intel variant, and seed 2 matched no other platform. The AMD EPYC 7763, which has no AVX-512, gave the Linux AMD variant on Windows too. On Linux, though, the 9V45 and 9V74 also gave the Linux AMD variant, so AVX-512 alone does not explain the difference: it is the combination of CPU and operating system (or how the libraries are built for it) that matters. On Windows, numpy detected only `X86_V3` on every runner, even those where it detected `X86_V4` (AVX-512) on Linux, while OpenBLAS chose its Haswell kernel on the 7763 and its SkylakeX kernel on the others.

On ARM Linux (Arm Neoverse-N2), `maximin` gave the same panels as Apple Silicon, so its two variants are really x86_64 against ARM64, across two quite different ARM designs and operating systems. `nash`, though, gave the Linux AMD variant on ARM Linux, not the Apple Silicon one. Each algorithm depends on different near-ties, so a platform can agree with one group for `maximin` and another for `nash`.

Windows on ARM (`windows-11-arm` runners) could not install the library at all. `cvxpy`, a dependency of the library itself (used by `nash`), and three of its dependencies (`clarabel`, `osqp` and `sparsediffpy`) have no ready-built wheels for Windows on ARM, and building `sparsediffpy` from source failed because it could not find an OpenBLAS library. So a selection cannot currently be run, or checked, on Windows on ARM without building those packages by hand.

Because GitHub assigns runners from a mixed pool, a CI job can land on either kind of CPU. Before both variants were recorded, this made the golden panel test look flaky, and look like it depended on the Python version. The CI test job logs the runner's CPU, memory and numpy SIMD support, so a failure can be matched to its hardware. Every push runs the tests with Python 3.14 on Linux x86_64, Linux ARM64, Windows x86_64 and macOS Apple Silicon, and with Python 3.12 and 3.13 on Linux x86_64. A weekly scheduled run, which can also be started by hand, runs every Python version on every platform, to check that the Python version still makes no difference.

### Not yet tested

- Windows on ARM, once its dependencies can be installed there
- other ARM CPUs on Linux, such as Neoverse-V2 or Ampere
- the `mip` backend's golden panels, and `leximin` and `diversimax`

Running the reproducibility tests on these platforms, and recording any new variants, will show which other details need to be kept alongside a seed.
