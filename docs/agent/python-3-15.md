# Python 3.15 support: findings and options

First written 2026-10-14 and updated 2026-11-04 and 2026-12-07, on the `python-3.15-support` branch. See `README.md` in this directory - this is a snapshot, so check PyPI and the code before acting on it.

## What the branch changes

- It is based on the SPEC 0 change (PR #176), which sets `requires-python = ">=3.12"` and relocks so that numpy 2.5.4 and scipy 1.18.1 are used on every Python version. The SPEC 0 policy is documented in `docs/quickstart.md`.
- `.github/workflows/main.yml`: adds `"3.15"` to the `tests-and-type-check` matrix. The 3.15 job builds the dependencies that lack cp315 wheels (cvxpy, osqp, qdldl) from source, using the runner's compiler and CMake (option 2 below). It used to install `libopenblas-dev` as well, but that was dropped on 2026-12-07 once a lock refresh removed the need for BLAS.
- `pyproject.toml`: does **not** yet add the `Programming Language :: Python :: 3.15` classifier. It gets added once the dependencies publish cp315 wheels, because until then `pip install` on 3.15 needs a compiler and CMake.

CPython 3.15.2 is a stable release, so `actions/setup-python` needs no `allow-prereleases` setting.

## Findings

### Our code works on 3.15

With every missing package built from source (see below), the full test suite passed on CPython 3.15.2: 483 passed and 9 skipped, the same result as 3.12 to 3.14. mypy was also clean. The remaining work is all about upstream packaging, not our code.

### Wheel availability

On a Python version with no matching wheel, uv falls back to building the sdist. Requires-python metadata is not the problem: none of these packages exclude 3.15. The problem is that compiled `cp314` wheels cannot load on 3.15. Only `abi3` (stable ABI) wheels are forward-compatible, which is why clarabel is not a blocker.

Status as of 2026-12-07, when the lock was refreshed. The one-week `exclude-newer` cooldown held highspy at 1.16.0 rather than 1.16.1.

| Package      | Was locked at  | Now locked at  | cp315 wheels on PyPI?                                                  |
| ------------ | -------------- | -------------- | ---------------------------------------------------------------------- |
| cvxpy        | 1.9.3          | 1.9.4          | **None in any release** (1.9.4 has cp311 to cp314t only)               |
| sparsediffpy | 0.6.1          | 0.10.0         | From 0.7.0. cvxpy 1.9.4 requires `sparsediffpy>=0.10.0,<0.11.0`, so fixed by refresh |
| highspy      | 1.15.1         | 1.16.0         | From 1.16.0 (2026-11-11), so fixed by refresh                          |
| osqp         | 1.1.3          | 1.1.3          | **None in any release** (cvxpy dependency)                             |
| qdldl        | 0.1.9.post1    | 0.1.9.post1    | **None in any release** (cvxpy and osqp dependency)                    |
| pyyaml       | 6.0.3          | 6.0.4          | From 6.0.4 (dev/docs dependency only), so fixed by refresh             |

These were resolved earlier: numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1, scs 3.3.1, markupsafe 3.0.4, memray 1.20.0 and cffi 2.1.1 all have cp315 wheels in the lock.

### Upstream status

- **cvxpy**: 1.9.4 (2026-11-28) moved to sparsediffpy 0.10, which fixed the sparsediffpy half of the problem ([cvxpy#3686](https://github.com/cvxpy/cvxpy/pull/3686), prompted by [cvxpy#3602](https://github.com/cvxpy/cvxpy/issues/3602)). But 1.9.4 itself still has no cp315 wheels, even though master has tested 3.15 since [cvxpy#3548](https://github.com/cvxpy/cvxpy/pull/3548). [cvxpy#3709](https://github.com/cvxpy/cvxpy/issues/3709) "Binary wheels for 3.15" was opened on 2026-12-07 with no reply yet.
- **highspy**: done. 1.16.0 ships cp315 wheels.
- **osqp**: an outside contributor opened [osqp-python#218](https://github.com/osqp/osqp-python/pull/218) "Build CPython 3.15 wheels" on 2026-11-09. It has no maintainer review, and the CLA check was unsigned at one point. The last commit to osqp-python is still 2026-06-12.
- **qdldl**: no 3.15 issues or PRs found. The last qdldl-python commit is still 2026-02-19. **This is now the most likely long-term blocker**, with osqp close behind.
- **pyyaml**: done. 6.0.4 ships cp315 wheels.

### Building from source no longer needs BLAS (after a lock refresh)

Checked 2026-12-07: with the lock refreshed as in the table above, `uv sync --python 3.15 --locked` with no OpenBLAS on the path builds only cvxpy, osqp and qdldl from source. That took about 40 seconds locally, and needs a C/C++ compiler and CMake but not BLAS. The full test suite then passed on CPython 3.15.2 (483 passed, 9 skipped) and mypy was clean. The lock was refreshed and the `libopenblas-dev` CI step removed on the same day.

The history below applies to the older lock, where sparsediffpy 0.6.1 was built from source.

Without BLAS, `uv sync --python 3.15 --locked` fails building sparsediffpy 0.6.1: `Could NOT find BLAS`.

With OpenBLAS available, the whole stack builds and installs. The local test used:

```bash
OB=/home/linuxbrew/.linuxbrew/opt/openblas
CMAKE_PREFIX_PATH=$OB PKG_CONFIG_PATH=$OB/lib/pkgconfig BLA_VENDOR=OpenBLAS \
  uv sync --python 3.15 --locked
```

This took about 80 seconds of wall-clock time on a many-core machine (around 730s of CPU time), so expect several minutes on a GitHub runner. On Ubuntu, `apt-get install libopenblas-dev` should be the equivalent.

This does not help end users. `pip install sortition-algorithms` on 3.15 still needs a C/C++ compiler and CMake (and, before the lock refresh, BLAS).

## Options

### 1. Wait

Leave the branch unmerged until cvxpy, osqp and qdldl publish cp315 wheels. Then refresh the lock (`uv lock -P cvxpy -P highspy -P osqp -P qdldl -P sparsediffpy -P pyyaml`), check that `uv sync --python 3.15 --locked` installs from wheels only, and merge.

### 2. Build from source in CI for the 3.15 job only

Build from source in the 3.15 job (the runner already has a compiler and CMake, and BLAS is no longer needed), and leave out the 3.15 classifier until wheels exist. CI then really tests our code on 3.15 and stays green, without PyPI advertising support most users can't install. When wheels arrive, check the job installs from wheels only and add the classifier. The cost is a slower 3.15 job, plus a build step that may break as sdists change.

### 3. Merge with the 3.15 job marked experimental

Add `continue-on-error: ${{ matrix.python-version == '3.15' }}` to the job, and leave out the 3.15 classifier. The job turns green on its own once wheels exist and the lock is refreshed. The downside is that people tend to ignore a job that's allowed to fail.

## Suggested path

Option 2 now (in place since 2026-12-07 without the BLAS step), then option 1's cleanup once wheels arrive. If osqp and qdldl are still missing cp315 wheels long after cvxpy has them, ask upstream (or check whether cvxpy has made osqp optional) rather than carrying the source build indefinitely.
