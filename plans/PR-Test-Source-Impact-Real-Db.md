# PR-Test-Source-Impact-Real-Db

## Why this slice exists

Issue #2598, deferred from #2597. `tests/test_b2b_source_impact.py` had two
faults:

1. At import time it loaded a second copy of
   `atlas_brain/api/b2b_dashboard.py` from its file path and wrote it over the
   real `sys.modules` entry, so two different `b2b_dashboard` module objects
   existed for the rest of the run.
2. Its database-facing tests never touched a database. Eight dashboard tests
   patched dashboard internals (`_pool_or_503`, `_build_source_health_query`,
   `get_capability`, `build_source_impact_ledger`, `get_db_pool`) and asserted
   on mock calls; two service tests and one MCP test fed canned rows through a
   mock pool. A source filter that was dropped from the SQL would have passed
   all of them. Because the patches targeted the file-path copy, the maturity
   sweep did not count them either.

AGENTS.md 3e.1 says a test that exists to prove a SQL filter uses a real
database. This slice does that.

Diff-budget override: the test file is a like-for-like rewrite (299 added, 285 removed) and the Postgres CI job is 80 lines of workflow; the plan doc is the rest. The rewrite cannot be split without leaving the file half on mocks, and without the CI job the new tests would never run.

### Problem-derived contract

- Root cause: the file reached around the code under test (a private module
  copy, patched internals, a fake pool) so nothing it asserted depended on
  what the SQL returns.
- Correct fix must touch/change: `tests/test_b2b_source_impact.py`, to import
  the real module and run the filters against Postgres; a CI job with a
  Postgres service, because integration tests are deselected from the unit
  gate and skip without a database URL.
- Must not change: any file under `atlas_brain`; the maturity-sweep
  baselines (an earlier push swapped the storage module's pool attribute with
  `monkeypatch`, which the storage ratchet rightly counted as two new internal
  mocks; the pool object is now used as it is); the unit-gate baseline; `tests/conftest.py`.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 3

1. `tests/test_b2b_source_impact.py` imports `atlas_brain.api.b2b_dashboard`
   normally and loses the `sys.modules` write, the mock pool and every patch.
2. Seven tests become `@pytest.mark.integration` tests on a real Postgres.
3. `.github/workflows/atlas_b2b_source_impact_checks.yml` (new) runs the file
   with a Postgres service and fails if any test in it is skipped.

### Review Contract

- Acceptance criteria:
  1. The file imports the real `b2b_dashboard`; no `sys.modules` write, no
     `patch`, no `MagicMock` -- settled by reading the diff.
  2. Source-health, telemetry, timeline and CSV export each return every
     seeded source for a blank source and exactly the named one for a named
     source -- settled by the integration tests, and by a mutation that
     disables the source filter (the four tests fail).
  3. The field baseline counts only current, non-duplicate rows of the named
     source, through the service, the dashboard route and the MCP tool --
     settled by the integration tests, and by a mutation that drops the
     duplicate and source filters (the three tests fail).
  4. An invalid source is rejected before the database is reached -- settled
     by a test that leaves the real pool unconnected: a route that reached
     for it would answer 503, and the test requires 400.
  5. The four maturity sweeps that see this file pass against unchanged
     baselines.
- Reachability proof: the CI job triggers on this test file, the three
  modules it exercises and the four migrations it applies.
- Affected surfaces: one test file and one new CI workflow.
- Risk areas: the tests build their schema from migrations 055, 056, 111 and
  277; a later migration that changes a column these queries read is not
  applied here.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

N/A - no guard, validator or admission rule changes.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `.github/workflows/atlas_b2b_source_impact_checks.yml`
- `plans/PR-Test-Source-Impact-Real-Db.md`
- `tests/test_b2b_source_impact.py`

## Mechanism

The `atlas_db` fixture skips unless `ATLAS_MIGRATION_TEST_DATABASE_URL` is
set (the convention the existing real-database tests use). It creates a
uniquely named schema, opens an asyncpg pool whose `search_path` is that
schema, and connects the process-wide `DatabasePool` (the object
`get_db_pool` returns) to it. It applies the four migrations that create the
tables the queries read, and afterwards drops the schema and puts the pool
back as it found it. The routes and the MCP tool then find the pool the way
they do in production, through `get_db_pool`; nothing in the dashboard, the
service or the MCP module is patched.

`_seed_scrapes` inserts three sources inside a seven-day window, a previous
window row and a forty-day-old row. `_seed_reviews` inserts five current
reviews for one source (four enriched), one for a second source, a stale
review and a cross-source duplicate. The expected numbers follow from those
rows.

## Intentional

- **The process-wide pool is connected by setting two private attributes of
  `DatabasePool`.** `initialize` reads the process's database settings, which
  are fixed at import and point at the configured Atlas database. Setting
  `_pool` and `_initialized` keeps every method of the real class in play
  while keeping the tests away from that database.
- **Schema from real migrations, not hand-written DDL.** A hand-kept copy of
  the tables would drift from the migrations.
- **The two service tests on canned rows become one test on real rows.** They
  proved ratio arithmetic on a fixed dict; the same ratios are now asserted on
  counts Postgres produced.
- **A skip fails the CI job.** Without that, a missing URL would turn the job
  green while proving nothing.

## Deferred

- Applying the full migration chain in the fixture. It cannot run on a fresh
  database (migrations from 076 on need a table no migration creates).
  Follow-up when that chain is repaired.
- `tests/test_memory_quality.py::TestRepetitionDetection` and
  `tests/test_voice_omni.py` still import a faked package for real use.
  Follow-up: mark them as needing the real package.

Parked hardening: none.

## Verification

Run locally against a throwaway Postgres 16 started for this purpose (not the
Atlas database):

- `tests/test_b2b_source_impact.py` with the database URL set: 15 passed.
- Without the URL: 8 passed, 7 skipped. Unit selection
  (`-m "not integration and not e2e"`): 8 passed, 7 deselected.
- Mutation 1, source filter disabled in the dashboard queries: the four
  dashboard filter tests fail (4 failed, 11 passed).
- Mutation 2, duplicate and source filters dropped from the field baseline:
  the service, dashboard-ledger and MCP tests fail (3 failed, 12 passed).
- Maturity sweeps for `atlas_brain/api`, `atlas_brain/mcp`,
  `atlas_brain/services/b2b` and `atlas_brain/storage`: ratchet gate passed against the unchanged
  baselines.
- No lint findings in the test file. ASCII check: passed.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_b2b_source_impact_checks.yml` | 80 |
| `plans/PR-Test-Source-Impact-Real-Db.md` | 157 |
| `tests/test_b2b_source_impact.py` | 584 |
| **Total** | **821** |
