# PR-Test-Own-Module-Restore

## Why this slice exists

#2594 to #2596 settled, in one place, whether a third-party module is real or
fake for a test run, and deferred the stubs of the repository's own modules
(`atlas_brain`, the `extracted_*` packages, `scripts`).

Measured on `origin/main` with a probe that inspects `sys.modules` after every
test, those are a different problem from the third-party ones. No test file
installs a stand-in for an own module at import time and leaves it. What
happens instead:

- One file, `tests/test_b2b_source_impact.py`, loads a second copy of
  `atlas_brain.api.b2b_dashboard` from its file path at import time and writes
  it over the real entry in `sys.modules`. From then on
  `sys.modules["atlas_brain.api.b2b_dashboard"]` and
  `atlas_brain.api.b2b_dashboard` are two different module objects for the
  rest of the run. That one is not fixed here (see Intentional, #2598).
- Fourteen test files replace an own module while a test runs: they drop it
  from `sys.modules` and import it again to exercise an import-time branch, or
  put a stand-in there. Two of them restore what they changed. The others
  leave the new copy (or the removal) in place for every later test.

A test file that bound `from package import module` at import time then holds
a different object from the one code importing lazily gets, so a patch applied
to one never reaches the other and the outcome depends on which files ran
first. `tests/conftest.py` already carries one fixture for exactly this
failure, limited to `importlib.reload(atlas_brain.config)`.

Diff-budget override: the fixture is 101 added lines and the test file that proves it 211; the plan doc is the rest. The fixture cannot ship without its tests and the plan is required for a non-Markdown diff, so there is no smaller reviewable piece.

### Problem-derived contract

- Root cause: nothing puts an own module back after a test replaces it, so
  each test file is trusted to do it and most do not.
- Correct fix must touch/change: `tests/conftest.py`, the single place that
  runs around every test, to snapshot the own modules before a test and put
  them back after it; a test file for the restore step. The import-time
  copy in `tests/test_b2b_source_impact.py` needs its own fix, which a
  per-test fixture cannot supply (#2598).
- Must not change: the fourteen files that replace modules (they keep
  working, and now cannot leak); any existing test body or assertion; the
  maturity-sweep baseline; the
  unit-gate baseline, except to remove entries this fix makes pass;
  third-party module handling; any file outside `tests` and `plans`.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 4

1. `tests/conftest.py` gains `own_modules`, `restore_own_modules` and the
   autouse fixture `_restore_own_modules`.
2. `tests/test_own_modules_restored.py` (new) tests the restore step and that
   the fixture is wired in.
3. `tests/unit_gate_baseline.txt` loses two entries: tests that failed in the
   full suite only because of a leaked module and now pass.

### Review Contract

- Acceptance criteria:
  1. A module a test replaced or removed is the original object again for the
     next test, in `sys.modules` and on its parent package -- settled by the
     new test file, including a two-step test that fails when the fixture's
     restore call is removed.
  2. The full unit suite has no test that fails on the branch and passes on
     `origin/main` -- settled by running both and comparing the failure lists.
- Reachability proof: an autouse fixture defined in `tests/conftest.py`
  applies to every test under `tests`, for any selection of files.
- Affected surfaces: test files only. No runtime module changes.
- Risk areas: a test that passed only because an earlier test left a
  replaced module behind. The full-suite comparison is the check for that.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

N/A - no guard, validator or admission rule changes. The fixture restores
state; it does not accept or reject input.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `plans/PR-Test-Own-Module-Restore.md`
- `tests/conftest.py`
- `tests/test_own_modules_restored.py`
- `tests/unit_gate_baseline.txt`

## Mechanism

To the import system a module is two things: its `sys.modules` entry and the
attribute on its parent package. `own_modules` records both for every
loaded module whose name starts with an owned prefix (`atlas_brain`,
`atlas_comms`, `atlas_edge`, `extracted_`, `scripts`). The fixture takes that
snapshot before a test and calls `restore_own_modules` after it:

1. Every module in the snapshot whose `sys.modules` entry is now another
   object, or gone, is put back.
2. Every parent-package binding that changed is put back to what the snapshot
   recorded. Some test files delete the attribute as well as the entry, so
   restoring the entry alone leaves a module its own package cannot reach. A
   binding that was absent before is removed again only when it is the
   replacement module.
3. A submodule first imported while its package was replaced is dropped. It
   was bound to the replacement, not to the package just put back; the next
   import loads it against the real one. Only a package whose module object
   was replaced or removed counts here. A package that only had its binding
   on its own parent repaired is the same object as before, so a submodule
   imported under it during the test is correctly bound and is kept.

Modules first imported during the test are otherwise left alone: a first
import is not a replacement.

## Intentional

- **Restore, not fail.** The alternative was to fail any test that leaves a
  module replaced. That needs each of the fourteen files rewritten around a
  shared helper and still depends on every future file using it. Restoring
  in one place is the same choice the config fixture above it made, and the
  same shape as `monkeypatch`: isolation by construction.
- **`tests/test_b2b_source_impact.py` is not changed here.** Its import-time
  second copy of `b2b_dashboard` cannot be seen by a per-test fixture, and
  fixing it properly is its own slice: importing the real module exposes ten
  patches of dashboard internals to the maturity sweep, and replacing those
  with a fake pool and SQL-text assertions was rejected in review (AGENTS.md
  3e.1 asks for a real database to prove a SQL filter). Tracked in #2598. The
  fixture neither helps nor worsens that file: the copy is in place before
  the first snapshot, so it is preserved as found.
- **The fourteen files keep their own reset code.** Removing it is cleanup
  with no behaviour change and would widen the diff to files this slice does
  not need to touch.

## Deferred

- `tests/test_b2b_source_impact.py`: import the real `b2b_dashboard` and
  cover the dashboard source filters with integration tests against a real
  Postgres in place of the patched internals. Tracked in #2598.
- A module that a test both imports for the first time and replaces is not
  in the snapshot and stays as the test left it. Follow-up only if a failure
  traces to it; none in the full-suite comparison did.
- `tests/test_memory_quality.py::TestRepetitionDetection` and
  `tests/test_voice_omni.py` import a faked package for real use. Follow-up:
  mark them as needing the real package (or a live service) so they are
  skipped in the unit suite, and drop the baseline entry.

Parked hardening: none.

## Verification

Full unit suite (`-m "not integration and not e2e"`, no live database, the
two files that fail collection on `origin/main` ignored in both runs), run on
`origin/main` and on this branch with a probe plugin that inspects
`sys.modules` after every test:

- `origin/main`: 120 failed, 25189 passed, 585 skipped.
- This branch (final shape, after the review fix): 118 failed, 25205 passed,
  585 skipped.
- Failing on the branch and not on `origin/main`: none.
- Failing on `origin/main` and not on the branch: two, both in
  `tests/test_truthful_artifact_routes.py`
  (`test_blog_manual_generate_backfills_missing_length_fields`,
  `test_blog_manual_generate_persists_first_pass_audit`). On `origin/main`
  they fail with `module 'atlas_brain.api' has no attribute 'blog_admin'`,
  the leak this slice removes. Both are removed from the unit-gate baseline.
- Probe: own modules left replaced, removed or detached from their package:
  25 events on `origin/main`, 3 on the branch. One is the import-time copy in
  `tests/test_b2b_source_impact.py` (#2598). The other two are the first and
  last test of a file whose own fixture installs stand-ins and removes them;
  nothing is left behind.

Two earlier versions of the fixture were rejected by this comparison. One
restored only the `sys.modules` entry and one also dropped late-imported
submodules; each made 29 tests fail in three files that pass alone, because
the package attribute was left deleted. Restoring the binding fixed all 29.

Focused runs:

- `tests/test_own_modules_restored.py`: 14 passed.
- Mutation: with the fixture's restore call removed, the wiring test in
  `tests/test_own_modules_restored.py` fails and the rest pass.
- Review fix (late import under a package whose binding alone was repaired):
  a test with real imports from a temporary package; with the eviction rule
  put back to "any restored name" it gives 1 failed, 13 passed. The files
  that reset modules, with the three that failed under the earlier fixture
  versions: 577 passed.
- No new lint findings in `tests/test_own_modules_restored.py`. ASCII check: passed.
- Cost: the full suite took 797 s on `origin/main` and 865 s on the branch in
  single runs on a shared workstation; three earlier branch runs took 830,
  832 and 878 s.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Test-Own-Module-Restore.md` | 204 |
| `tests/conftest.py` | 101 |
| `tests/test_own_modules_restored.py` | 211 |
| `tests/unit_gate_baseline.txt` | 2 |
| **Total** | **518** |
