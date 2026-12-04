# Nash shows the "basic solution" notice on ordinary data

Written 2026-12-04. Found while implementing `docs/agent/test-properties.md`.
Not investigated beyond what is below.

## What was seen

`find_random_sample` adds the `basic_solution_warning` message to the report
whenever the distribution uses more panels than there are people in the pool
(`len(committees) > people.count`, in `core.py`).

On the 36-person `small_oracle` synthetic dataset (`tests/synthetic_data.py`,
panel of 8), a normal nash run with the default backend and seed 1 produced a
distribution over 63 panels, all with positive probability, and so showed the
notice. Maximin on the same data used 36 panels and did not. On the 60-person
`medium` dataset neither algorithm triggered it (nash used 40 panels).

The nash result itself is correct: the tests confirm its selection
probabilities match an independently computed optimum.

## Why it probably happens

There is always an optimal distribution using at most (pool size + 1) panels.
An LP solver, as used by maximin, naturally returns one of those. Nash is
solved by a general convex solver (SCS via cvxpy), which has no reason to
return a sparse answer and happily spreads weight over every panel it was
given. So for nash, with a small pool, exceeding the pool size looks like
normal behaviour rather than something odd. This is my reasoning, not
something I have confirmed.

## Things to decide

- The wording says the distribution _is_ a "basic solution". As far as I can
  tell the check detects the opposite: more panels than a basic solution would
  need. Worth checking against the original code this was ported from.
- The message asks the user to email a named individual with details of their
  run. If nash triggers this routinely on small pools, users will be asked to
  send reports that are not useful, to someone outside this project.
- Options: only show it for maximin and leximin; reword it; or drop it.

## How to reproduce

```python
from sortition_algorithms.core import run_stratification
from tests.synthetic_data import small_oracle_dataset

d = small_oracle_dataset()
ok, panels, report = run_stratification(d.features, d.people, d.number_people_wanted, d.settings("nash", "highspy", 1))
assert "basic solution" in report.as_text()
```
