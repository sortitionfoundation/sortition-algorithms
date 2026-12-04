# Plan: tests for seed reproducibility and for maximin / nash selection properties

Status: implemented 2026-12-04; every step in section 7 is done.
Leximin is out of scope (no Gurobi licence, so it cannot be exercised).

## 1. Summary

A small source fix first, then two new test modules plus shared synthetic data:

| File                                 | Purpose                                                                                                                       |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| `maximin.py`, `nash.py` (source)     | Fix: iterate in sorted order so a seed gives the same panel in every process (section 2.1)                                    |
| `tests/synthetic_data.py`            | Deterministic builders for the synthetic people/feature datasets, plus an independent "oracle" that computes the true optimum |
| `tests/test_reproducibility.py`      | A seed gives the same panel every time; different seeds give different panels                                                 |
| `tests/test_selection_properties.py` | Maximin and nash distributions have the properties the paper promises                                                         |
| `tests/reproducibility_runner.py`    | Tiny script run in a subprocess by the cross-process test                                                                     |

**The research turned up a real bug**: with the current code a seed is
reproducible only _within one Python process_. Run the same seed in a fresh
process and you get a different panel. See section 2.1. Decision: fix it
first, as its own commit.

Everything that calls a solver is marked `slow`, so `just testfast` stays
under 3 seconds.

Related write-ups in `docs/agent/future_work/`:

- `diversimax-seed-repeatability.md` (side finding, section 2.5)
- `selection-provenance.md` (review of the "record everything needed to
  reproduce a selection" idea, summarised in section 8)

## 2. Research findings

All experiments used throwaway scripts outside the repo; no source was changed.
Environment: Python 3.13, highspy, cvxpy 1.9.3 (SCS), `mip` installed locally.

### 2.1 Seeds are not reproducible across processes (bug)

Experiment: 60 people, 3 features, panel of 10, seeds 1/2/3, each run twice in
the same process and then again in separate processes with `PYTHONHASHSEED`
set to 0, 1 and 2.

|                         | same process, same seed                   | different processes, same seed                        |
| ----------------------- | ----------------------------------------- | ----------------------------------------------------- |
| maximin / highspy       | identical (3/3 seeds)                     | **differ** (only 1 of 9 pairwise comparisons matched) |
| nash / highspy          | identical                                 | **differ** (0 of 9 matched)                           |
| maximin, nash / mip-cbc | identical                                 | **differ**                                            |
| legacy                  | identical                                 | identical                                             |
| diversimax              | **1 of 3 seeds not repeatable** (see 2.5) | identical                                             |

Cause: `maximin.py` and `nash.py` iterate over `set`/`frozenset` objects of
person-id strings. String hashing is randomised per process, so the iteration
order changes, which changes the order of variables, constraints and objective
terms handed to the solver, and the order of the final committee list that the
lottery draws from. The sites are:

- `maximin.py`: `for agent_id in covered_agents` (lines 47, 96, 162, 235, 241),
  `committee_list = list(committees)` (256), `for committee in committees` (102),
  `for agent_id in committee` / `in new_set` when building constraint sums.
- `nash.py`: `entitlements = list(covered_agents)` (51), the objective sum (168),
  `committees = list(committee_set)` (298).

Verified fix: in a scratch copy I replaced those iterations with sorted ones
(`sorted(covered_agents)`, `sorted(committees, key=sorted)`). All 12
combinations of (maximin, nash) x (highspy, mip-cbc) x (seed 1, 2, 3) then gave
byte-identical output under `PYTHONHASHSEED` 0, 1 and 2. It was about 10 changed
lines over the two files.

Since normal use is "run the CLI again with the same seed", which is a new
process each time, I think this means the feature does not currently work for
maximin and nash, rather than merely being untested.

### 2.2 Which backends can be exercised

- `highspy`: always available, the only backend CI runs.
- `mip` / `mip-cbc`: installed locally, but deliberately not in the dev
  dependency group (`pyproject.toml` says it makes tests hang intermittently).
- `mip-highs`: fails locally with `FileNotFoundError: HiGHS not found` (needs
  the `highsbox` package).
- `mip-gurobi`: no licence here.
- CBC prints solver chatter ("Optimal - objective value ...") straight to
  stdout from C. pytest's default fd-level capture hides it, but check the
  output is pristine when running with `-s`. (It also means the subprocess
  runner must write its JSON somewhere other than a stdout shared with CBC;
  see 4.2.)

Different backends give different panels for the same seed. With the ordering
fix applied, highspy and mip-cbc disagreed on all 6 of (maximin, nash) x
(seed 1, 2, 3). So any stored expected result must be keyed by backend. This
also means `docs/benchmarking.md` line 202 ("Both backends produce identical
selection results for the same random seed") is wrong and should be corrected
(step 8).

**Optional backends (decided: support them).** Tests run on every backend
that actually works on the machine, and skip the rest automatically:

- A helper in `tests/synthetic_data.py` (or `tests/helpers.py`),
  `usable_backends()`, probes each of `highspy`, `mip-cbc`, `mip-highs`,
  `mip-gurobi` by trying `create_solver(backend)` and solving a two-variable
  problem inside `try/except`. A probe is better than checking whether a
  package is importable, because `mip-highs` and `mip-gurobi` can be
  importable yet unusable (missing shared library, missing licence).
- Tests are parametrised over all four backend names; a backend that fails the
  probe is skipped with the reason. On CI that leaves `highspy` only, so
  nothing changes there, and no new dependencies are added.
- Everything except the golden table needs no stored values (the oracle and
  the "same seed twice" checks are backend-independent), so those tests are
  fully live on any optional backend the moment it is installed.
- The golden-value test, for a backend with no recorded entry, calls
  `pytest.xfail("no golden panels recorded for <backend>")` and includes the
  panels it actually got, so recording them is a copy and paste. Once recorded
  it becomes a normal test.

On the Gurobi trial licence: the `gurobipy` package from PyPI ships with a
size-limited trial licence, but Doctor Chewie checked and it is also limited
to 30 days. So it allows a one-off exploration (for example, running the
property tests against `mip-gurobi` or leximin once on these small datasets),
but nothing repeatable and nothing in CI. Consequences for this plan:

- Do not record golden values for `mip-gurobi`; nobody could re-check them
  once the trial lapses. It stays in the `xfail` state described above.
- Leximin stays out of scope. If a one-off exploration is ever done, write
  the results up in `docs/agent/future_work/` rather than adding tests that
  will silently skip for ever after.
- The probe approach still holds: with an expired or absent licence the
  backend fails the probe and its tests skip.

### 2.3 An independent oracle is cheap, if the dataset is small

**What "type" means here.** It is not a feature value. A person's _type_ is
their complete combination of values across all features, i.e. one cell of the
cross-tabulation. With gender (male, female) and age (young, middle, old)
there are 5 feature values but 2 x 3 = 6 types: (male, young), (male, middle),
(male, old), (female, young), (female, middle), (female, old). Two people of
the same type are indistinguishable to the quotas, which is what makes the
shortcut below valid. (It assumes no household checking; the oracle is only
used on datasets without address columns.)

People of the same type are interchangeable, so by symmetry an optimal
distribution exists that treats them equally. That lets us compute the true
optimum without using any of the code under test:

1. Group people into types.
2. Enumerate every panel _composition_ (how many people of each type are on
   the panel) that fits the quotas and panel size.
3. Solve a small LP (maximin) or concave problem (nash) over compositions,
   where the probability of a person of type `t` is the expected number of
   type-`t` seats divided by the number of type-`t` people in the pool.

On a 36-person, 2-feature, 6-type dataset with a panel of 8 there are 97
compositions and the oracle takes 0.02s. On the 60-person, 3-feature, 18-type
dataset (2 x 3 x 3) the enumeration did not finish in 10 minutes. So: **oracle
checks need a dataset with roughly 6 to 8 types**; larger datasets get
oracle-free checks only.

Results on the 6-type dataset (seeds 1 and 2, highspy and mip-cbc, 8 runs):

| Check                                                 | Oracle            | maximin runs       | nash runs           |
| ----------------------------------------------------- | ----------------- | ------------------ | ------------------- |
| minimum selection probability                         | 0.190476 (= 4/21) | 0.190476 every run | 0.190476            |
| sum of log probabilities                              | -54.95116         | -55.04 to -55.24   | -54.95116 every run |
| largest gap from oracle's per-person nash probability |                   | 0.05 to 0.10       | < 0.0001            |
| sum of all probabilities                              | 8 (panel size)    | 8.000000           | 8.000000            |
| runtime per distribution                              |                   | 0.1 to 0.3s        | 0.15 to 0.7s        |

So the oracle agrees with the implementation to about 6 decimal places.

There is also a hand-checkable bound, and this one is about feature values:
for a feature value with quota maximum `m` held by `g` people in the pool,
those people share at most `m` seats, so their average probability is at most
`m / g`, and the maximin value is at most the smallest such ratio. On both
datasets that bound was exactly achieved (4/21: at most 4 "middle" seats
shared by 21 middle-aged people; and 2/15), which gives a second,
calculator-level expected value.

### 2.4 Things the experiments say about test design

- **Maximin's per-person probabilities are not unique**, only the minimum is
  (maximum varied between 0.36 and 0.43 across seeds). Tests must assert on the
  minimum, never on individual people. Nash's per-person probabilities _are_
  unique, so they can be compared person by person.
- **My two datasets do not separate the algorithms on minimum probability**:
  nash also achieved the maximin value on both. What does separate them is the
  sum of logs (maximin is 0.1 to 0.4 worse, far outside tolerance). So a nash
  implementation would pass the maximin minimum check on these datasets. A
  dataset where nash's minimum is clearly below maximin's would be stronger;
  see step 3 of the implementation steps.
- `run_stratification` leaves the global random provider seeded. Tests need a
  fixture that calls `set_random_provider(0)` afterwards so they do not leak
  determinism into other tests.
- Seed `0` means "unseeded" (`secrets`). Do not test that with "two runs
  differ": with around 15 panels in the support, two independent draws collide
  too often. Assert on the provider type instead.
- Observation, not for this work: nash returned 63 to 66 panels for a pool of
  36, which triggers `basic_solution_warning`. Worth a future-work note if
  that is unexpected.

### 2.5 Diversimax repeatability (side finding)

Diversimax with seed 1 on the 60-person dataset gave two distinct panels over
four in-process runs; seeds 2 and 3 were stable. It was stable across
processes. Not investigated and not part of this work. Written up in
`docs/agent/future_work/diversimax-seed-repeatability.md`.

### 2.6 The paper

The Nature paper (Flanigan, Gölz, Gupta, Hennig, Procaccia, 2021) was not
re-fetched; the properties below are from my knowledge of it and should be
sanity-checked by someone who knows it well:

- Every panel that can be drawn satisfies all quotas (and household rules).
- The algorithm outputs a distribution over panels; each person's selection
  probability is the total weight of panels containing them, and these sum to
  the panel size.
- Maximin makes the lowest selection probability as high as possible (leximin
  then repeats this for the second lowest, and so on). The paper's headline
  comparison is that the legacy greedy method leaves some people with
  near-zero probability.
- Nash maximises the product (geometric mean) of selection probabilities.
- Anyone who appears in at least one feasible panel gets a probability above 0.

## 3. Synthetic datasets (`tests/synthetic_data.py`)

Built in code from fixed tables of counts, with no random generation, so they
cannot drift. Ids are zero-padded (`p000`) so sorted order is obvious.
"Types" below are as defined in 2.3.

| Name                     | Shape                                                                | Used for                                              |
| ------------------------ | -------------------------------------------------------------------- | ----------------------------------------------------- |
| `small_oracle`           | 36 people, gender x age (6 types, counts 2/9/6/4/12/3), panel 8      | Oracle comparisons                                    |
| `medium`                 | 60 people, gender x age x region (18 types, skewed counts), panel 10 | Reproducibility, oracle-free properties               |
| `with_households`        | `medium` plus address columns with some shared addresses             | Household rule holds in every panel                   |
| `uncoverable` (optional) | small pool where one person fits no feasible panel                   | That person gets probability 0, everyone else above 0 |

The tables used in the experiments (min-max quotas; counts listed with the
last feature varying fastest):

- `small_oracle`: gender male 3-5, female 3-5; age young 2-3, middle 2-4,
  old 2-3. Counts for (male, female) x (young, middle, old): 2, 9, 6, 4, 12, 3.
- `medium`: gender male 4-6, female 4-6; age young 2-4, middle 3-5, old 2-4;
  region north 3-5, south 3-5, east 1-3. Counts for gender x age x
  (north, south, east): 1, 2, 1, 3, 5, 2, 6, 8, 3, 2, 3, 1, 4, 4, 2, 5, 6, 2.

The module also holds `oracle_maximin(features, people, k)` and
`oracle_nash(features, people, k)` as described in 2.3. They use `cvxpy`,
which is already a runtime dependency, so **no new libraries are needed**.

## 4. `tests/test_reproducibility.py`

Parametrised over algorithm (`legacy`, `maximin`, `nash`) x backend (all four
names, unusable ones skipped per 2.2), calling `run_stratification` with
`settings.random_number_seed`. Legacy ignores the backend, so it runs once.
Diversimax is excluded (2.5). Tests 1 to 5 are marked `slow`.

1. **Same seed, same process**: run twice, panels are equal. Passes today.
2. **Same seed, fresh processes**: run `tests/reproducibility_runner.py` in
   two subprocesses with `PYTHONHASHSEED=1` and `PYTHONHASHSEED=2`; each writes
   its panel as JSON to a file path given as an argument (not stdout, which
   CBC pollutes); the two results are equal. **Fails today** for maximin and
   nash (section 2.1). This is the test that really locks the feature in.
3. **Different seeds differ**: seeds 1, 2, 3 give at least two distinct panels.
4. **Expected panels (golden values)**: a table keyed by
   `(algorithm, backend, seed)` giving the expected panel. Recorded for 3
   seeds x (maximin, nash, legacy) on `highspy` only. A backend with no entry
   gets an imperative `pytest.xfail` that reports the panels obtained (2.2).
   The table's comment says plainly that it is a tripwire: a HiGHS, cvxpy/SCS
   or numpy upgrade may legitimately change it, and gives the one-line command
   to regenerate. If it proves noisy across the CI Python versions (3.12 to
   3.14), drop it and rely on tests 1 and 2.
5. **Multiple selections**: `number_selections=5` with a seed returns the same
   list of panels twice.
6. **Unit level** (not `slow`, these take milliseconds and use no solver
   run): `set_random_provider(42)` then a sequence of `uniform` / `randbelow`
   calls repeats after re-seeding; `set_random_provider(0)` and `None` give a
   `GenSecrets`.

## 5. `tests/test_selection_properties.py`

All marked `slow`. Parametrised over backend (as in section 4) and two seeds,
calling `find_distribution_maximin` / `find_distribution_nash` directly (after
`set_random_provider(seed)`) so the tests see the whole distribution, not one
panel. Reuse `calculate_marginals` and `distribution_okay` from
`tests/test_committee_generation.py` (move them to `tests/helpers.py`).

Both algorithms, all datasets:

1. Every panel in the distribution is feasible (size, quotas, households).
2. Panel probabilities are each in [0, 1] and sum to 1.
3. Per-person probabilities sum to the panel size.
4. Every person has probability above 0 (on `uncoverable`: exactly the
   expected person is 0).

Maximin:

5. `small_oracle`: minimum probability equals the oracle value, tolerance 1e-3
   (the algorithm's own stopping tolerance `EPS` is 5e-4; observed error ~1e-6).
6. `small_oracle` and `medium`: minimum probability equals the hand-computed
   bound (4/21 and 2/15). Stated as literal fractions in the test so a human
   can check them.
7. `medium`: minimum probability is at least nash's minimum (minus tolerance).

Nash:

8. `small_oracle`: sum of log probabilities equals the oracle's, tolerance 1e-2
   (observed error < 1e-5).
9. `small_oracle`: each person's probability equals the oracle's for their
   type, tolerance 5e-3 (observed < 1e-4).
10. `medium`: sum of logs is at least maximin's (minus tolerance).

Lottery (the step from distribution to actual panel), no solver needed after
the distribution is computed once:

11. `lottery_rounding(committees, probabilities, 1000)` returns 1000 panels and
    each panel's count is within 1 of `probability * 1000` (observed worst
    deviation 0.97).
12. Seeded statistical check: draw one panel 2000 times with
    `lottery_rounding(..., 1)`; each person's selection frequency is within a
    generous band (about 4 standard errors) of their probability. Seeded, so
    not flaky.

End to end:

13. `run_stratification` on `medium` for each algorithm returns success and a
    panel meeting every quota. (`tests/test_core.py` covers some of this
    already; add only what is missing.)

Expected cost: under 1s per parametrised case, roughly 30 to 40s in total for
both files on highspy. That roughly doubles `just test` (currently 20 to 30s)
and adds nothing measurable to `just testfast`. To keep the slow suite from
growing more than it must, compute each (dataset, algorithm, backend, seed)
distribution once in a module-scoped fixture and let all the checks above
share it; that should bring the real figure well under the estimate.

## 6. Decisions made

- **A. Cross-process bug**: fix first, as its own commit (`fix: make seeded
  maximin and nash selections independent of hash order`), before any tests.
  Note this changes which panel any given seed produces, so it deserves a
  line in the release notes.
- **B. Golden values**: small table, 3 seeds x maximin/nash/legacy, `highspy`
  only, treated as a tripwire with a documented regenerate command. Other
  backends are `xfail` until someone records values for them.
- **C. Legacy** is included in the reproducibility tests. Diversimax is not;
  its issue is written up in `docs/agent/future_work/`.
- **D. Marker**: everything that runs a solver is `slow`. Only the
  millisecond unit tests in 4.6 are unmarked.
- **E. Optional backends**: `mip-cbc`, `mip-highs` and `mip-gurobi` run when
  usable on the machine and skip otherwise (2.2).
- **F. Selection provenance** (section 8): reviewed, recommended as a
  separate story, not part of this work.

## 7. Implementation steps

1. **DONE.** Sort the set iterations in `maximin.py` and `nash.py` listed in 2.1. Run
   `just test` and `just check`. Commit on its own.
2. **DONE.** Write `tests/synthetic_data.py` with the datasets, the two oracle functions
   and `usable_backends()`.
3. **DONE** (found one: `separating_dataset`, maximin 0.25 against nash 0.20). Spend a short, time-boxed effort looking for a small dataset where nash's
   minimum probability is at least 0.01 below maximin's; if found, add it as a
   third oracle dataset and assert that gap. If not, move on.
4. **DONE.** Move `calculate_marginals`, `probabilities_well_formed`,
   `allocation_feasible`, `distribution_okay` into `tests/helpers.py` and
   update the import in `tests/test_committee_generation.py`.
5. **DONE** (each oracle test was confirmed to fail with the two algorithms swapped). Write `tests/test_selection_properties.py` (section 5), test first where
   it makes sense: check each oracle test fails if pointed at the wrong
   algorithm.
6. **DONE** (the cross-process and golden tests were confirmed to fail with the step 1 fix reverted). Write `tests/reproducibility_runner.py` and `tests/test_reproducibility.py`
   (section 4). Record the `highspy` golden values.
7. **DONE** (20 of 20 runs clean, 6 of them under fixed hash seeds 0 to 5 with mip installed; `just testfast` is unchanged at about 2.2 seconds after making the oracle import cvxpy lazily; `just test` went from about 24 to about 70 seconds locally with mip installed, of which about 30 seconds is highspy). Run the new tests 20 times in a loop, and under `PYTHONHASHSEED` 0 to 5, to
   confirm there is no flakiness. Check output is pristine, including with mip
   installed. Confirm `just testfast` is still under 3 seconds.
8. **DONE** (there is no changelog file, so the note that seeds now select different panels is in the fix commit message only). Docs: add a short "Reproducible selections" note where
   `random_number_seed` is documented (`docs/concepts.md` around line 285)
   stating what is guaranteed: same seed, same data, same algorithm, same
   backend and same library versions on the same machine give the same panel.
   Correct the false claim in `docs/benchmarking.md` line 202.
9. **DONE** (`nash-basic-solution-warning.md`). If the nash support-size warning (2.4) is unexpected, add a note for it in
   `docs/agent/future_work/`.

## 8. Review: recording everything needed to reproduce a selection

Full write-up in `docs/agent/future_work/selection-provenance.md`. Short
version:

**I think it is a good idea, worth doing, and a separate story.** It is not
huge (my guess is a day or two including tests and docs) but it changes how
production randomness is generated, which deserves its own review rather than
riding along with a test-writing change.

- **Always using a seed is sound, with two conditions.** The generated seed
  must be large (128 bits from `secrets`, not the current 31-bit `randint`),
  and the report containing it must be treated as revealing the whole draw.
  After the fact that is the point; it must just never be shown before the
  selection is final.
- **It makes a selection re-checkable, not provably fair.** Someone can
  confirm "this seed and this data give this panel". Nobody can confirm the
  organiser did not run it twenty times and keep the result they liked. That
  needs the seed to come from somewhere public (dice rolled in front of
  people, a published lottery draw), which the existing `random_number_seed`
  setting already supports. Related: `docs/cli.md` currently suggests using
  today's date as an "auditable" seed, which is predictable in advance and so
  is weaker than it sounds.
- **What to record**: seed, algorithm, backend, sortition-algorithms version,
  versions of highspy / mip / cvxpy / scs / numpy, Python version, OS and CPU
  architecture, and ideally a hash of the input data. All cheap to collect.
  The `random_seed_set` report message already exists in `report_messages.py`
  but nothing emits it.
- **Cross-platform**: I would not promise that macOS on ARM, Windows on x86
  and Linux on x86 agree, and I cannot test it from here. Legacy probably
  does agree everywhere (pure Python arithmetic). Maximin and nash go through
  compiled floating-point solvers, where different CPUs and builds can break
  ties differently. So: record the platform, promise reproducibility only for
  a matching environment, and find out the real answer cheaply by running the
  golden-value test from this plan on macOS and Windows CI runners.

How it touches this plan: nothing blocks. The ordering fix in step 1 is a
prerequisite for it, the golden table gives it a ready-made cross-platform
experiment, and the wording of the docs note in step 8 is deliberately the
same guarantee the provenance record would back up.
