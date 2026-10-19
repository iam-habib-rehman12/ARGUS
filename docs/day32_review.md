# Day 32 review — locked environment bootstrap

- Date: 2026-10-03 (Asia/Karachi)
- Gate: accepted after user-reported local lock, policy and full-suite checks
- Issue: `ARGUS-038`

## Question → experiment → evidence → conclusion

**Question.** Can the documented setup both expose the `src/argus` package to
`unittest` and preserve the repository's pinned runtime distributions?

**Observed failure.** The reported plain test command first produced three
module-import errors because the active interpreter could not import `argus`.
After package discovery was enabled, the Day 14 environment check reported
`joblib=1.6.0`, while both repository lock files require `joblib==1.5.3`.
The two symptoms have separate causes: `src/` packaging needs an editable
installation, and that installation must not re-resolve dependencies outside
the exact lock files.

**Change.** README setup now installs both the Day 14 runtime lock and the Day
22 CPU-CNN lock, installs the project editable with `--no-deps`, checks the
environment, and only then runs tests. It explicitly warns against using the
editable `.[cnn]` extra as a substitute for the locks. A regression test pins
this documented order.

**Conclusion.** The repository now documents a lock-first installation path
that addresses both observed failure modes. The user's follow-up reports no
broken installed requirements, a passing repository policy check, and 259
passing tests. The full suite includes the Day 14 exact-environment test, so
the checked distributions—including `joblib==1.5.3`—match the frozen lock.

## User verification command

Run from the repository root with the intended Python 3.12 environment active:

```powershell
python -m pip install -r requirements-lock.txt -r requirements-day22-cnn-lock.txt
python -m pip install --no-deps -e .
python -m pip check
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

**Reported evidence (2026-10-03).** `pip check`: “No broken requirements
found.” Repository policy: pass, 338 candidate paths. Full test suite: 259
tests in 42.772 seconds, `OK`; this includes exact runtime-lock reconciliation.
The exact Python patch version was not included with this output.

The Day 31 smoke test regenerated its tracked report under the local Python
runtime. That runtime-specific report change was preserved, but is not part of
the locked Day 31 replay evidence and must not be bundled into an unrelated
environment/documentation commit.

## Scope

This is a reproducibility/engineering correction only. It does not change the
dataset split, model, augmentation, metrics, or research conclusions. No new
dataset or hardware work is required.
