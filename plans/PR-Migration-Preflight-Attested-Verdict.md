# PR-Migration-Preflight-Attested-Verdict

## Why this slice exists

The read-only migration preflight exits 2 on the deployed database on every
run, although all eight names it reports attest as reviewed history and the
runner admits pending migrations there. An exit status that is always 2
cannot signal a new, unreviewed discrepancy. This implements the accepted
contract `plans/PR-Migration-Preflight-Attested-Verdict-Contract.md`
(#2615): with `--attest-known-reconciliations` the script reports the
runner's own admission verdict.

Diff-budget override: the script and runner change is 86 added and 48 removed lines across two files; the 314 added test lines are seven updated assertions and eight tests covering the contract's eleven criteria, each run through the real script function and the real attestation.

### Problem-derived contract

Root cause: `_status` in `scripts/check_migration_content_integrity.py`
decided the status from the raw content report alone. The script gathered
attestation evidence with its own candidate selection and only attached it
to the output. The runner's decision lived in private helpers in
`atlas_brain/storage/migrations/__init__.py` that the script could not call.

Correct fix must touch/change: the runner's attestation helpers (make them
the one public verdict both callers use, and carry the evidence entries on
the result), the script (drop its own selection, decide the status from the
shared result, add the `admission` object), the runbook step that interprets
the result, and the tests that pinned exit 2 for attested history.

Must not change: which pending migrations the runner applies or refuses; the
runner's log lines; the report function; the reviewed records and their
probes; the script's behavior without the flag; exit 3 for an attestation
that cannot be determined; the read-only transaction.

## Scope (this PR)

Ownership lane: eom/migration-content-integrity
Slice phase: Production hardening
Max files: 5

- `atlas_brain/storage/migrations/__init__.py`: the three attestation
  helpers lose their leading underscore
  (`MigrationContentEvidenceAttestation`,
  `attest_migration_content_evidence`,
  `unattested_migration_content_evidence`). The result gains `attestations`,
  the evidence entries the probe returned. A new
  `attested_migration_content_evidence` returns the settled names in report
  order; the log function uses it in place of its inline copy.
- `scripts/check_migration_content_integrity.py`: calls
  `attest_migration_content_evidence`, re-raises a stored failure, and
  decides the status from `unattested_migration_content_evidence`. New
  status `attested_drift` with exit 0. New `admission` object on attested
  runs. Its own candidate selection is removed.
- `docs/MIGRATION_CONTENT_INTEGRITY_RUNBOOK.md`: step 3 describes the three
  outcomes.
- `tests/test_migration_content_integrity_preflight.py`: the seven tests of
  a fully attested single name now expect exit 0 and `attested_drift`;
  eight tests are added.

### Execution model (R8, AGENTS.md 3k.4)

One operator process, one connection, one read-only transaction, as before.
No thread, lock, retry or file is added.

Components:

- **`attest_migration_content_evidence`**, existing runner code, read-only.
  One call per script run, inside the script's read-only transaction. Closes
  V3, V4, V7, I1.

Explicit assumptions, not covered by a component:

- The script does not take the runner's advisory lock. Its output is a
  point-in-time receipt; the runner decides again under its lock.

### Review Contract

- Acceptance criteria (ids are the contract's):
  - C1, C2, C3, C7, C9.
    `test_attested_run_exit_status_is_the_runner_admission_verdict` (three
    cases: every name attested, one entry not attested, one name with no
    reviewed record). Each case also runs the runner's admission check on
    the same report and asserts it refuses exactly when the script exits 2.
  - C1, C2, C3 (lists).
    `test_attested_run_lists_every_reported_name_once_and_keeps_the_report`.
  - C4. `test_non_attested_evidence_status_is_unattested`
    (`recovery_required`, `schema_binding_required`); `not_attested` is the
    second case of the verdict test.
  - C5. `test_run_without_attestation_flag_keeps_exit_2_and_adds_no_admission`.
  - C6. `test_attested_run_without_reported_names_keeps_its_status`.
  - C8. `test_attestation_failure_is_not_reported_as_a_verdict`: the script
    function raises, which `_main` already maps to exit 3
    (`test_main_redacts_database_failure_details`, not edited).
  - C11. `test_name_reviewed_only_for_the_other_category_is_not_probed`.
- Harness: the file's existing `FakeConnection` and
  `_Migration379PreflightConnection`, which answer the real attestation
  function's catalog queries. No first-party function is patched. The
  failure case uses a subclass of `FakeConnection` whose catalog read
  raises.
- boundary-probe: attested history must pass (C1); one failed entry, one
  unreviewed name and each non-attested status must not pass (C2, C3, C4);
  mixed attested and unattested input (C2, C3); empty reported set (C6);
  the flag absent (C5). Six mutants were run and reverted, each failing at
  least one test: ignoring the evidence (8 failed); counting any evidence
  entry as attested (167 failed); dropping unattested names from the
  verdict (169 failed); applying the verdict without the flag (3 failed);
  selecting candidates from the combined reviewed set (1 failed, C11);
  swallowing an attestation failure (1 failed, C8).
- effect-trace: exit 0 for attested history | `_status`, which returns
  `attested_drift` only when `unattested_migration_content_evidence` is
  empty for this run's attestation | the script run against the deployed
  database returned exit 0 with all eight names under `admission.attested`,
  and exit 2 without the flag.
- mechanism: one verdict function shared by runner and script | the
  strongest available here, since a second copy is a proxy | justified.
- restriction: exit 2 for fully attested history | forensic truth, which
  the status word, the unchanged report lists and the evidence entries
  carry | corrected. Kept: exit 2 without the flag and for any unattested
  name; exit 3 when attestation cannot be determined.
- Reachability proof: `run_migration_content_integrity_preflight` is the
  script's only path to a status; `run_migrations` remains the only runner
  caller of the renamed helpers.
- Affected surfaces: the script's exit status and JSON on attested runs;
  the runbook. Nothing reads the exit status automatically: the script is
  named only in the runbook, its tests, plan documents and the path filter
  of `.github/workflows/atlas_migrations_runner_checks.yml`.
- Risk areas: unreviewed drift reported as exit 0. The attested sets come
  only from the reviewed probes returning `"attested"` in this run, per
  category.
- Not covered: a real PostgreSQL catalog in these tests (the fixture
  connection stands at that boundary); the deployed run above covers it
  once, by hand.
- Reviewer rules triggered: R1, R2, R10, R14.

### Closure declarations

- **Places that decide attested versus unattested: CLOSED, ENUMERATED.**
  One, `attest_migration_content_evidence` with its two readers
  `attested_migration_content_evidence` and
  `unattested_migration_content_evidence`. The runner's log, the runner's
  admission and the script all read them.
- **Evidence statuses: CLOSED by construction.** Only `"attested"` enters
  the attested sets; every other status, including one added later, is
  unattested.
- **Script statuses: CLOSED, ENUMERATED.** `verified`, `legacy_unverified`,
  `attested_drift`, `unresolved_drift`, `could_not_determine`, and the
  three target-confirmation statuses, unchanged.
- **Candidate selection: CLOSED.** The script has none of its own.

### Boundary-change enumeration

- Exit status of an attested run where every reported name is attested: 2
  becomes 0, with status `attested_drift`.
- New payload key `admission` on attested runs.
- F6: a reported name whose only reviewed record is for the other category
  no longer gets an evidence entry. No verdict changes: measured with the
  real probes, such a name is `not_attested` today.
- Runner: names only. No admission rule, log line or query changes.

### Deployed-config probing

Run read-only from this branch against the deployed database
(`host=localhost, port=5433, db=atlas`) on 2027-01-02:

- With `--attest-known-reconciliations`: exit 0, status `attested_drift`,
  counts verified 13, legacy_unverified 333, mismatched 2, missing_source
  6; two names under `admission.attested.mismatched`, six under
  `admission.attested.missing_source`, none unattested; eight evidence
  entries, all `attested`.
- Without the flag: exit 2, `unresolved_drift`, no `admission` key.

### Files touched

- `atlas_brain/storage/migrations/__init__.py`
- `docs/MIGRATION_CONTENT_INTEGRITY_RUNBOOK.md`
- `plans/PR-Migration-Preflight-Attested-Verdict.md`
- `scripts/check_migration_content_integrity.py`
- `tests/test_migration_content_integrity_preflight.py`

## Mechanism

The script builds the content report, then, when the flag is set, calls the
runner's `attest_migration_content_evidence` inside the same read-only
transaction. If that result carries a failure the script raises it, which
ends the run `could_not_determine`. Otherwise `_status` asks
`unattested_migration_content_evidence` for the reported names the
attestation did not settle: none means `attested_drift` and exit 0, any
means `unresolved_drift` and exit 2. The payload's evidence entries are the
ones the attestation returned, and `admission` lists the attested and
unattested names per category.

## Intentional

- **Exit 0 for attested history reverses a written runbook decision.** The
  operator confirmed it at contract review.
- **The helpers are renamed, not aliased.** One name per function; the
  runner was their only user.
- **The script re-raises the stored failure.** The runner logs and refuses;
  a receipt that cannot be determined must not carry a verdict.
- **`attestations` is typed `tuple[object, ...]`.** The eight evidence
  classes share no base; the script only calls `as_payload()` on them, as
  it did before.
- **The C7 test calls the runner's private admission helper.** That helper
  is the decision the script must match; comparing against anything else
  would test a copy.

## Deferred

- A repeatable-read snapshot for the report and the evidence.
- The legacy ledger rows with no recorded hash.
- Carried from #2612: on-loop normalizers in the input provider, ingestion
  diagnostics and sales brief; CPU cost of the FAQ build; concurrent
  encodes by the intent router; `graphiti-wrapper` revision; three failing
  tests in `tests/test_faq_deflection_paid_postgres_smoke.py` on `main`.

Parked hardening: none.

## Verification

- `pytest` on `tests/test_migration_content_integrity_preflight.py`,
  `tests/test_migrations_runner.py` and the seven other test files that
  touch this code, with `ATLAS_DB_PORT=1`: 411 passed, 111 skipped.
- Six mutants, each failing the tests, then reverted (see Review Contract).
- The deployed read-only runs above.
- `scripts/check_ascii_python.sh`: pass.
- The plan gates pass for this file.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/storage/migrations/__init__.py` | 66 |
| `docs/MIGRATION_CONTENT_INTEGRITY_RUNBOOK.md` | 24 |
| `plans/PR-Migration-Preflight-Attested-Verdict.md` | 236 |
| `scripts/check_migration_content_integrity.py` | 68 |
| `tests/test_migration_content_integrity_preflight.py` | 327 |
| **Total** | **721** |
