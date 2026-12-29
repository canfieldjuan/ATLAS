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
  rest of the run.
- Fourteen test files replace an own module while a test runs: they drop it
  from `sys.modules` and import it again to exercise an import-time branch, or
  put a stand-in there. Two of them restore what they changed. The others
  leave the new copy (or the removal) in place for every later test.

A test file that bound `from package import module` at import time then holds
a different object from the one code importing lazily gets, so a patch applied
to one never reaches the other and the outcome depends on which files ran
first. `tests/conftest.py` already carries one fixture for exactly this
failure, limited to `importlib.reload(atlas_brain.config)`.

Diff-budget override: the fixture is 101 added lines and the test file that proves it 211; the plan doc and the dashboard-test rewrite, which replaces about as many lines as it adds, are the rest. The fixture cannot ship without its tests and the plan is required for a non-Markdown diff, so there is no smaller reviewable piece.

### Problem-derived contract

- Root cause: nothing puts an own module back after a test replaces it, so
  each test file is trusted to do it and most do not.
- Correct fix must touch/change: `tests/conftest.py`, the single place that
  runs around every test, to snapshot the own modules before a test and put
  them back after it; `tests/test_b2b_source_impact.py`, whose replacement
  happens at import time where no per-test fixture can see it; a test file
  for the restore step.
- Must not change: the fourteen files that replace modules (they keep
  working, and now cannot leak); test bodies outside
  `tests/test_b2b_source_impact.py`; the maturity-sweep baseline; the
  unit-gate baseline, except to remove entries this fix makes pass;
  third-party module handling; any file outside `tests` and `plans`.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 5

1. `tests/conftest.py` gains `own_modules`, `restore_own_modules` and the
   autouse fixture `_restore_own_modules`.
2. `tests/test_b2b_source_impact.py` imports the real
   `atlas_brain.api.b2b_dashboard` instead of loading a second copy.
3. `tests/test_own_modules_restored.py` (new) tests the restore step and that
   the fixture is wired in.
4. `tests/unit_gate_baseline.txt` loses two entries: tests that failed in the
   full suite only because of a leaked module and now pass.
5. The eight dashboard tests in `tests/test_b2b_source_impact.py` that
   patched `b2b_dashboard` internals run the real functions instead (see
   Mechanism).

### Review Contract

- Acceptance criteria:
  1. A module a test replaced or removed is the original object again for the
     next test, in `sys.modules` and on its parent package -- settled by the
     new test file, including a two-step test that fails when the fixture's
     restore call is removed.
  2. The full unit suite has no test that fails on the branch and passes on
     `origin/main` -- settled by running both and comparing the failure lists.
  3. `tests/test_b2b_source_impact.py` leaves `sys.modules` and the package
     attribute pointing at one `b2b_dashboard` -- settled by the probe at
     collection.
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
- `tests/test_b2b_source_impact.py`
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

In `tests/test_b2b_source_impact.py` a `dashboard_db` fixture installs a real
`DatabasePool` as the process pool with a recording stand-in for the asyncpg
pool underneath, and puts the previous pool back afterwards. The dashboard
tests assert on the SQL and arguments the routes really send (no `$2`
placeholder and one argument for a blank source; `source = $2` and two
arguments for a named one), on the real capability registry and on the real
impact ledger, where before they asserted that a mock had been called.

The fixture is autouse and function-scoped. pytest sets up higher-scoped
fixtures first, so a module- or class-scoped fixture that installs stand-ins
for its whole file is inside the snapshot and is not undone between that
file's tests. `monkeypatch` and a test's own cleanup run before this
fixture's teardown, so a test that restores its own changes is seen as
unchanged.

## Intentional

- **Restore, not fail.** The alternative was to fail any test that leaves a
  module replaced. That needs each of the fourteen files rewritten around a
  shared helper and still depends on every future file using it. Restoring
  in one place is the same choice the config fixture above it made, and the
  same shape as `monkeypatch`: isolation by construction.
- **`tests/test_b2b_source_impact.py` drops its fallback stub** for an
  environment where `atlas_brain.api` cannot be imported. The file imports
  `atlas_brain.mcp.b2b.pipeline` and other `atlas_brain` modules
  unconditionally a few lines later, so it never ran in such an environment.
- **The dashboard tests stop mocking `b2b_dashboard` internals in this
  slice.** Importing the real module made the file's ten patches of it
  visible to the maturity sweep, whose ratchet then failed. Raising the
  baseline was rejected by the operator; hiding the patches again by keeping
  the file-path load is the defect this slice removes. So the tests now run
  the real `_pool_or_503`, `_build_source_health_query`, `get_capability`
  and `build_source_impact_ledger`, and the sweep baseline is unchanged.
- **asyncpg is still faked.** It is the external boundary; the unit suite has
  no database. Everything above it, including `DatabasePool`, is real.
- **The fourteen files keep their own reset code.** Removing it is cleanup
  with no behaviour change and would widen the diff to files this slice does
  not need to touch.

## Deferred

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
- This branch: 118 failed, 25204 passed, 585 skipped.
- Failing on the branch and not on `origin/main`: none.
- Failing on `origin/main` and not on the branch: two, both in
  `tests/test_truthful_artifact_routes.py`
  (`test_blog_manual_generate_backfills_missing_length_fields`,
  `test_blog_manual_generate_persists_first_pass_audit`). On `origin/main`
  they fail with `module 'atlas_brain.api' has no attribute 'blog_admin'`,
  the leak this slice removes. Both are removed from the unit-gate baseline.
- Probe: own modules left replaced, removed or detached from their package
  after a test: 25 events on `origin/main`, 2 on the branch. The 2 are the
  first and last test of a file whose own fixture installs stand-ins and
  removes them; nothing is left behind.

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
  versions: 577 passed. The full suite was not re-run after this fix; the
  change only narrows which late imports are dropped.
- `tests/test_b2b_source_impact.py` after the dashboard tests were moved to
  real functions: 17 passed. With `tests/test_own_modules_restored.py` and two
  neighbouring dashboard test files: 135 passed.
- Maturity sweep for `atlas_brain/api` against the unchanged `origin/main`
  baseline: exit 0, `b2b_dashboard.py` score 317 as before.
- No new lint findings in the three test files. ASCII check: passed.
- Cost: the full suite took 797 s on `origin/main` and 878 s on the branch in
  single runs on a shared workstation; two intermediate branch runs took 830
  and 832 s.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Test-Own-Module-Restore.md` | 234 |
| `tests/conftest.py` | 101 |
| `tests/test_b2b_source_impact.py` | 172 |
| `tests/test_own_modules_restored.py` | 211 |
| `tests/unit_gate_baseline.txt` | 2 |
| **Total** | **720** |
