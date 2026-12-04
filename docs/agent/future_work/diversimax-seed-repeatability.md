# Diversimax: a seed does not always give the same panel

Written 2026-12-04. Found while researching `docs/agent/test-properties.md`.
Not investigated beyond what is below.

## What was seen

Running `run_stratification` with `selection_algorithm="diversimax"`, the
default `highspy` backend and a fixed `random_number_seed`, several times in
one Python process:

| Seed | Distinct panels over 4 runs |
| ---- | --------------------------- |
| 1    | **2**                       |
| 2    | 1                           |
| 3    | 1                           |

The result was the same in three separate processes (`PYTHONHASHSEED` 0, 1
and 2): seed 1 always misbehaved, seeds 2 and 3 never did. Comparing the
first run of each process, all three processes agreed with each other for
every seed. So this is not the hash-ordering bug found in maximin and nash;
it looks like a later run in the same process differing from the first.

Each run took about 0.05s, nowhere near the 30 second time limit.

## How to reproduce

Dataset (the `medium` dataset from the test plan): 60 people, panel of 10.

- Quotas (min-max): gender male 4-6, female 4-6; age young 2-4, middle 3-5,
  old 2-4; region north 3-5, south 3-5, east 1-3.
- People: ids `p000` to `p059`, assigned in order to each combination of
  gender x age x region (region varying fastest, then age), with these
  counts: 1, 2, 1, 3, 5, 2, 6, 8, 3, 2, 3, 1, 4, 4, 2, 5, 6, 2.

Build fresh `features` and `people` for each run, create `Settings` with
`selection_algorithm="diversimax"` and `random_number_seed=1`, call
`run_stratification(features, people, 10, settings)` four times, and compare
the sorted panels.

## Guesses, untested

- `DiversimaxOptimizer.optimize` creates its solver with `mip_gap=0.1`. If
  several panels are within 10% of optimal, which one HiGHS stops on may
  depend on something not controlled by the seed.
- Something carried over between runs in one process: the global `random`
  state is re-seeded each run, so the likelier suspects are state inside
  highspy, or an ordering inside the pandas / scikit-learn encoding step that
  differs after the first call.
- The intersection shuffle uses `np.random.default_rng(random_provider().randint())`,
  which is seeded, so it is probably not the cause, but it is the only
  explicit randomness in the module and worth ruling out first.

## Suggested first steps

1. Reproduce, then check whether it is always run 1 versus runs 2 to 4, or
   varies.
2. Set `accepted_gap=0.0` and see if the difference disappears.
3. Compare the objective values of the differing panels: equal values mean a
   tie-break, different values mean an early stop.

## Why it matters

Diversimax is excluded from the seed reproducibility tests in the test plan
because of this. Until it is understood, the documentation should not promise
that a seed reproduces a diversimax selection.
