# Recording everything needed to reproduce a selection

Written 2026-12-04. A review of an idea from Doctor Chewie, raised while
planning `docs/agent/test-properties.md`. Nothing here is implemented.

## The idea

1. Always run with a seed. When the user gives none, generate one with the
   `secrets` module and record it in the run report.
2. Also record whatever else is needed to repeat the run: at least the
   selection algorithm and solver backend; probably library versions; maybe
   platform details.

## Verdict

Good idea, worth doing, as its own story. Rough size: a day or two with tests
and docs. It should not ride along with the test work because it changes how
production randomness is produced.

It depends on the hash-ordering fix in the test plan (without that, a seed
does not reproduce a maximin or nash selection in a new process at all).

## What it gives you, and what it does not

**Gives: re-checkability.** Anyone holding the input data and the provenance
record can re-run and confirm that this seed produces this panel. That
catches tampering with the result after the draw, and honest mistakes.

**Does not give: proof the draw was fair.** An organiser can run the
selection many times and publish the run they prefer; every one of those runs
has a perfectly valid seed. Recording the seed neither helps nor hurts here,
and today's unseeded behaviour has the same weakness. Closing that gap needs
the seed to be fixed publicly _before_ the run, from a source nobody controls
(dice rolled in front of witnesses, a published lottery draw). The existing
`random_number_seed` setting already allows that; it is a process question,
not a code one. It may be worth saying so in the docs.

Related: `docs/cli.md` (around line 355) suggests "use today's date or
similar" as a seed for auditable results. A date is predictable, so anyone
can work out the panel in advance or choose the day to suit. That advice
should probably change whatever happens with this idea.

## Is "always seed" safe?

Today, no seed means every random draw comes from the operating system via
`secrets`. The proposal replaces that with: draw one seed from `secrets`,
then feed it to Python's ordinary `random` generator. Two things to get right:

- **Seed size.** `RandomProvider.randint()` gives 31 bits, about 2 billion
  values. That is few enough to try them all, so it must not be used for
  this. Use `secrets.randbits(128)`; `random.seed` accepts integers of any
  size. The solvers only take 32-bit seeds, but those are already derived
  from the provider, so nothing changes there.
- **The record is the draw.** Once the seed is written down, anyone with the
  data can compute the panel. That is intended after the fact. It means the
  seed must never be logged or shown before the selection is final, and the
  report should be handled with the same care as the result.

Python's generator is not designed for secrecy (its future output can be
predicted from enough past output), but with a single process doing one
selection and a secret 128-bit seed I do not see a practical attack that the
current design prevents and this one allows. I am fairly confident of that,
not certain; it is the part most worth a second opinion.

A side benefit: one code path instead of two (`GenSecrets` could go), and
every production run becomes reproducible by default.

A cost: `random_number_seed = 0` currently means "unseeded". That stays
workable (0 or absent means "generate one"), but the meaning shifts and the
docs in `concepts.md`, `advanced.md` and `api-reference.md` that say "avoid
fixed seeds in production, the library uses `secrets`" all need rewording.

## What to record

| Item                                              | Needed?    | Notes                                                                                   |
| ------------------------------------------------- | ---------- | --------------------------------------------------------------------------------------- |
| Seed                                              | Yes        | The `random_seed_set` message already exists in `report_messages.py`; nothing emits it  |
| Selection algorithm, solver backend               | Yes        | Different backends give different panels for the same seed (verified)                   |
| Panel size, number of selections, address columns | Yes        | Part of the question being asked                                                        |
| sortition-algorithms version                      | Yes        | Any change to the algorithm code can change the panel                                   |
| highspy, mip, cvxpy, scs, numpy versions          | Yes        | These do the numerical work; a new version can break ties differently                   |
| Python version                                    | Yes, cheap | Probably does not matter in practice, but not guaranteed                                |
| OS and CPU architecture                           | Yes, cheap | See next section                                                                        |
| Hash of the input people and features data        | Strongly   | Otherwise "same data" cannot be checked; order of rows matters and must be part of it   |

All of it is available from the standard library (`importlib.metadata`,
`platform`, `hashlib`), so no new dependencies. I would add it as a structured
block on the `RunReport` (so the CLI, Google Sheets output and library users
all get it) rather than as free text.

## Would different platforms agree?

Honest answer: I do not know, and I would not promise it.

- **Legacy** very likely agrees everywhere. It is plain Python arithmetic on
  top of the `random` module, whose output for a given seed is the same on
  every platform. Python only formally guarantees that for `random.random()`
  across versions, not for `randrange` / `choice`, though those have not
  changed in many years.
- **Maximin and nash** run through compiled solvers (HiGHS, CBC, SCS) doing
  floating-point arithmetic. Different CPUs, compilers and maths libraries
  can produce results that differ in the last digit, and when two panels are
  equally good that is enough to pick a different one. The final answer is
  one specific panel, so "nearly the same" is not the same.
- I have only run on Linux x86, so this is reasoning, not measurement.

Recommended position: record the platform, and state the guarantee as "same
inputs and same environment give the same panel". Then measure: the
golden-value test in the test plan, run on macOS and Windows CI runners,
answers the question directly for the cost of a CI matrix entry. If they all
agree, the guarantee can be widened.

## Suggested shape if it goes ahead

1. `set_random_provider` generates a 128-bit seed when given none and returns
   the seed used; `run_stratification` records it.
2. A small function gathers the provenance block; `RunReport` carries it.
3. A way to feed a recorded block back in and check the panel matches (even
   just a documented recipe at first), with a clear message when the
   environment differs from the recorded one.
4. Reword the seed guidance in the docs, including the date-as-seed advice.
5. Tests: generated seed is recorded and re-running with it gives the same
   panel; provenance block contains the expected fields.

## Open questions

- Is being able to re-run a past selection actually wanted by the people who
  commission assemblies, or is the uniform lottery over published panels
  (`number_selections`) the preferred transparency route?
- Should the seed be shown in the normal report, or only in a separate
  record, given that it reveals the draw?
- Diversimax does not currently reproduce reliably from a seed (see
  `diversimax-seed-repeatability.md`); it would need fixing or excluding.
