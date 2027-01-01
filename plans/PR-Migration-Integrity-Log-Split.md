# PR-Migration-Integrity-Log-Split

## Why this slice exists

Every process that runs the migration runner logs one ERROR at each start,
"Migration content integrity mismatch", naming eight migrations that are all
reviewed history and all attest against the deployed database. A new,
unreviewed mismatch would appear inside the same line. This implements the
accepted contract `plans/PR-Migration-Integrity-Log-Split-Contract.md`
(#2613): attested names are logged at INFO, every other name at ERROR.

Diff-budget override: the runner change is 129 added and 48 removed lines in one file, most of it the existing attestation body moved into one function; the 257 test lines are eight tests, one per contract criterion, each run through the real runner and the real attestation function.

### Problem-derived contract

Root cause: `_log_migration_content_integrity` logged the raw content report
(`atlas_brain/storage/migrations/__init__.py`), and the attestation that
decides which reported names are settled ran later, inside
`_unresolved_pending_migration_content_evidence`, and only when a migration
was pending.

Correct fix must touch/change: where the runner obtains the attestation
(once per report, before the log), the log function (split by that
attestation), and the admission helper (read the same attestation instead of
running its own).

Must not change: which pending migrations are applied or refused; the report
function; the reviewed records and their probes; the preflight script; the
legacy-rows INFO line; the text of the ERROR line and of the refusal errors.

## Scope (this PR)

Ownership lane: eom/migration-content-integrity
Slice phase: Production hardening
Max files: 3

- `_attest_migration_content_evidence` (new): the attestation body moved
  out of the admission helper unchanged, returning a frozen
  `_MigrationContentEvidenceAttestation`. An exception from the attestation
  function is returned in that value, not raised.
- `_log_migration_content_integrity(report, attestation)`: one INFO line
  for attested names, one ERROR line for the rest. When attestation failed,
  the ERROR line names every reported name and carries the failed names and
  the exception.
- `_unresolved_pending_migration_content_evidence(report, attestation)`:
  now synchronous. It raises today's `PendingMigrationContentIntegrityError`
  from the stored exception, or returns the unattested names.
- `run_migrations`: attests once after each of its two reports and passes
  that value to the log and to admission.
- Eight new tests in `tests/test_migrations_runner.py`. No existing test is
  edited.

### Execution model (R8, AGENTS.md 3k.4)

In-process, on the runner's one connection, under the migration advisory
lock it already holds. No thread, lock or file is added.

Components:

- **`attest_known_historical_migration_reconciliations`**, existing,
  read-only. One call per report. Closes M1, M5, F3.
- **PostgreSQL session advisory lock**, existing, already held at both call
  sites. Orders two runs.

Explicit assumptions, not covered by a component:

- A schema change made outside the runner between the attestation and a
  pending migration is not detected, as today. The attestation now happens
  a few statements earlier in the same locked run.

### Review Contract

- Acceptance criteria (ids are the contract's):
  - C1. `test_all_attested_content_evidence_is_logged_at_info_only`.
  - C2. `test_unreviewed_content_evidence_is_logged_at_error_only`.
  - C3. `test_mixed_content_evidence_puts_each_name_in_exactly_one_line`.
  - C4. `test_reviewed_name_that_fails_attestation_stays_at_error`.
  - C5. `test_attestation_failure_without_pending_logs_error_and_returns`.
  - C6. `test_attestation_failure_with_pending_logs_error_and_refuses`.
  - C7. `test_log_and_pending_admission_share_one_attestation`.
  - C8. `tests/test_migrations_runner.py` existing tests and
    `tests/test_b2b_campaign_partner_migration_repair.py`,
    `tests/test_b2b_company_signal_promotion_migration_repair.py`,
    `tests/test_b2b_watchlist_alert_events_migration_repair.py`,
    `tests/test_eom_public_onboarding_migration_repair.py`,
    `tests/test_presence_unknown_count_migration_repair.py` are not edited
    and pass.
  - C9. `tests/test_migration_content_integrity_preflight.py` is not edited
    and passes.
  - C10. `test_clean_ledger_logs_no_content_evidence_and_does_not_attest`.
- Harness: the existing `_AttestedReconciliationPool` in
  `tests/test_migrations_runner.py`, which answers the real attestation
  function's catalog queries. No first-party function is patched: C7 and
  C10 count the ledger probe the real attestation sends, recorded by a
  subclass of that pool.
- boundary-probe: a settled name must not be an ERROR (C1); an unsettled
  name must not be demoted (C2, C4); mixed input (C3); failure of the check
  itself with and without a pending migration (C5, C6). Two mutants were
  run: ignoring the attestation status fails C4 and existing admission
  tests; logging every name at ERROR fails C1, C3, C4 and C7. A third,
  attesting twice for one report, fails C7.
- Reachability proof: `run_migrations` is the only caller of the three
  helpers, at both of its report sites.
- Affected surfaces: the start-up log of `atlas_brain/main.py`,
  `atlas_brain/main_eom.py`, `atlas_brain/mcp/invoicing_server.py`,
  `atlas_brain/mcp/invoicing_draft_writer_server.py` and
  `atlas_brain/mcp/crm_server.py`. A start with a reviewed name and nothing
  pending now issues the attestation's read-only catalog queries.
- Risk areas: a real mismatch demoted to INFO. The attested set can only
  come from the reviewed probes returning `"attested"` in this run.
- Not covered: a real PostgreSQL catalog in these tests (the fixture pool
  stands at that boundary, as it does for the existing admission tests).
- Reviewer rules triggered: R1, R2, R8, R10.

### Closure declarations

- **Places the runner logs the content report: CLOSED, ENUMERATED.** Two,
  both now attest first and log the split.
- **Places the runner decides admission from content evidence: CLOSED,
  ENUMERATED.** Two, both read the attestation taken for the report they
  act on.
- **Reviewed names: CLOSED, derived** from the record tuples in
  `atlas_brain/storage/migrations/reconciliation.py`. No name or list is
  added.
- **Other reporters of the same evidence: OPEN, deferred.** The preflight
  script is unchanged.

### Boundary-change enumeration

- Log level of an attested name: ERROR to INFO.
- Pending-migration admission: the rule is unchanged. Its helper no longer
  runs the attestation; it reads the one taken for the same report. The
  refusal messages and their causes are the same strings and exceptions.

### Deployed-config probing

- Both deployed units log this logger at INFO: the `atlas-api` and
  `atlas-invoicing-mcp` journals for the 2027-01-01 restart each show the
  INFO "legacy ledger rows" line next to the ERROR line.
- The read-only preflight was re-run against the deployed database
  (`host=localhost, port=5433, db=atlas`) on 2027-01-01 with
  `--attest-known-reconciliations`: 2 mismatched and 6 missing-source
  names, all 8 with status `attested`. After this code is deployed the
  start-up ERROR line should be absent and one INFO line should name the 8.

### Files touched

- `atlas_brain/storage/migrations/__init__.py`
- `plans/PR-Migration-Integrity-Log-Split.md`
- `tests/test_migrations_runner.py`

## Mechanism

`run_migrations` builds the content report, then calls
`_attest_migration_content_evidence` once. That function intersects the
reported names with the reviewed name sets, calls the existing attestation
for those candidates, and returns which mismatched and missing-source names
came back `"attested"`, or the exception if the call raised. The log
function and the admission helper both take that value. A name is in the
INFO line only if it is in the attested set; otherwise it is in the ERROR
line. Admission raises from the stored exception when there is one, exactly
where it raised before.

## Intentional

- **The failure is carried in the result instead of raised.** The log must
  still name the evidence when attestation fails, and a start with nothing
  pending must still succeed, as it does today.
- **The failed-attestation ERROR is one line, with the cause appended.**
  It starts with today's text, so a watcher on that text still fires.
- **`except Exception`, as before.** The previous helper caught the same
  class at the same call; cancellation still propagates.
- **The attestation result is a frozen dataclass with empty defaults.** "No
  reported names" and "no reviewed names" are the same empty value, so the
  log and admission need no separate branch for them.
- **No setting.** The split follows the reviewed records; a log-level knob
  would be a second source of truth.

## Deferred

- The preflight script's exit status when every name is attested.
- The legacy ledger rows with no recorded hash.
- Carried from #2612: on-loop normalizers in the input provider, ingestion
  diagnostics and sales brief; CPU cost of the FAQ build; concurrent
  encodes by the intent router; `graphiti-wrapper` revision; three failing
  tests in `tests/test_faq_deflection_paid_postgres_smoke.py` on `main`.

Parked hardening: none.

## Verification

- `pytest tests/test_migrations_runner.py
  tests/test_migration_content_integrity_preflight.py` and the five repair
  test files, with `ATLAS_DB_PORT=1`: 317 passed, 47 skipped.
- Two mutants, each failing the new tests, then reverted (see Review
  Contract).
- `scripts/check_ascii_python.sh`: pass.
- The plan gates pass for this file.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/storage/migrations/__init__.py` | 177 |
| `plans/PR-Migration-Integrity-Log-Split.md` | 207 |
| `tests/test_migrations_runner.py` | 248 |
| **Total** | **632** |
