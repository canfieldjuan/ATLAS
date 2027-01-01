# PR-Migration-Integrity-Log-Split-Contract

## Why this slice exists

Every service that runs the migration runner logs one ERROR at each start:
"Migration content integrity mismatch", naming eight migrations. All eight
are reviewed history with a reconciliation record in the code, and all eight
attest against the deployed database. The line needs no action, and a new,
unreviewed mismatch would appear inside the same line, next to the eight.

This document is the contract only. It changes no code. Implementation starts
after the operator accepts it.

### Problem-derived contract

Read from the code on `main` at `3da3996ee`:

- `run_migrations` builds a content report and logs it once per run, before
  it knows whether anything is pending
  (`atlas_brain/storage/migrations/__init__.py:721-725`). After a forward
  recovery it builds and logs a second report (`:850-854`).
- `_log_migration_content_integrity` logs every mismatched and
  missing-source name at ERROR (`:228-240`). It does not consult the
  reviewed records.
- The reviewed records are consulted only by
  `_unresolved_pending_migration_content_evidence` (`:243-313`), and the
  runner calls that only when a migration is pending (`:768-770`, `:780`,
  `:860`). With nothing pending the run returns before it.
- That function asks `attest_known_historical_migration_reconciliations`
  (`atlas_brain/storage/migrations/reconciliation.py:4648`) about the
  reported names that have a reviewed record, and treats a name as resolved
  only when its attestation status is `"attested"`.
- The reviewed names are a closed set derived from the record tuples
  (`reconciliation.py:1070-1081`, `:1400-1417`).
- `scripts/check_migration_content_integrity.py` is a separate read-only
  preflight. It exits 2 whenever the report has a mismatched or
  missing-source name, attested or not.

Observed on the deployed database (`host=localhost, port=5433, db=atlas`) on
2027-01-01, through that script with `--attest-known-reconciliations`:

| Class | Count |
|---|---:|
| verified | 13 |
| legacy_unverified | 333 |
| mismatched | 2 |
| missing_source | 6 |

All eight mismatched and missing-source names returned status `attested`.
The `atlas-api` and `atlas-invoicing-mcp` journals for the three hours
before the check hold the ERROR line and no "Refusing to apply pending"
line.

Cost of attesting at every start: the whole script took 0.15 s and 0.26 s
without attestation and 0.19 s and 0.20 s with it, two runs each. The
difference is inside the run-to-run spread.

Root cause: the log is written from the raw report, before and apart from
the attestation that already decides which of those names are settled.

Correct fix must touch/change: the two places the runner logs the report,
and where the runner obtains the attestation, so the log and the admission
decision read one result.

Must not change: which pending migrations the runner applies or refuses; the
report function and its four classes; the reviewed records; the attestation
probes; the preflight script's output and exit codes; the "legacy ledger
rows" INFO line.

## Scope (this PR)

Ownership lane: eom/migration-content-integrity
Slice phase: Production hardening
Max files: 1

This PR adds this document only.

### Terms

- **Run**: one call of `run_migrations`.
- **Reported name**: a migration name the content report lists as
  mismatched or missing source.
- **Reviewed name**: a reported name with a record in the reconciliation
  module's closed set.
- **Attested name**: a reviewed name whose attestation in this run returned
  status `"attested"`.
- **Unattested name**: every other reported name. That is a name with no
  reviewed record, a reviewed name whose attestation returned any other
  status, and every reviewed name when attestation raised.

### Behavior

- **M1. Every reported name is logged, in exactly one of two lines.**
  Attested names go in one INFO line. Unattested names go in one ERROR line.
  Each line keeps the split between mismatched and missing source, and
  names every migration it covers.
- **M2. The ERROR line is written only when there is an unattested name.**
  A run whose reported names are all attested logs no ERROR for content
  integrity.
- **M3. The INFO line is written only when there is an attested name.**
- **M4. The ERROR line keeps today's text.** It starts "Migration content
  integrity mismatch:" and carries `mismatched=` and `missing_source=`, so
  an existing alert or grep on that text still fires, now only for names
  that need action.
- **M5. The log and the admission decision use one attestation per
  report.** The set the runner logs as attested is the set it treats as
  resolved when it decides whether pending migrations may run. The runner
  does not attest the same report twice.
- **M6. Attestation now runs at every run that has a reviewed name,
  pending or not.** Today it runs only when a migration is pending.
- **M7. The second report, after a forward recovery, is logged by the same
  rule** with its own attestation.

### Invariants

- **I1.** The attested set is derived from the reconciliation module's
  records and probes. The logger holds no list of names of its own.
- **I2.** Which pending migrations are applied, refused, or preceded by a
  forward recovery is unchanged for every input.
- **I3.** `migration_content_integrity_report` returns what it returns
  today. Attested names stay in `mismatched` and `missing_source`.
- **I4.** Attestation stays read-only. Logging writes nothing to the
  database.
- **I5.** Logging never fails a run that would succeed today. See F1.
- **I6.** The preflight script is not edited.

### Failure cases

- **F1. Attestation raises, nothing pending.** Every reported name is
  logged in the ERROR line, and the log says attestation could not be
  completed, with the exception. The run returns normally, as it does
  today.
- **F2. Attestation raises, a migration is pending.** Every reported name
  is logged in the ERROR line as in F1, then the run raises
  `PendingMigrationContentIntegrityError` with today's message and cause.
- **F3. A reviewed name's attestation returns a status other than
  `"attested"`.** That name is in the ERROR line. Other names are
  unaffected.
- **F4. A reported name has no reviewed record.** It is in the ERROR line
  whatever the other names' status.
- **F5. No reported name.** Neither line is written, and attestation is not
  called.

State table for one report:

| Reported names | Attestation | INFO line | ERROR line | Pending admitted |
|---|---|---|---|---|
| none | not called | no | no | as today |
| all reviewed | all attested | all names | no | as today: yes |
| all reviewed | one not attested | the attested ones | that one | as today: no |
| some not reviewed | reviewed ones attested | the attested ones | the unreviewed ones | as today: no |
| any reviewed | raises | no | all names, with the failure | as today: run raises if pending |
| none reviewed | not called | no | all names | as today: no |

### Concurrency

- The report and its attestation run on the runner's one connection while
  it holds the migration advisory lock, as the report does today. Two
  services starting together run them one after the other.
- Attestation reads the catalog at a point in time. A schema change made
  outside the runner between the attestation and a pending migration is
  not detected by this slice, and is not detected today. The forward
  recovery keeps its own re-attestation inside its transaction
  (`__init__.py:827-832`); this slice does not touch it.
- M5 removes one gap that a naive fix would add: with two attestations per
  report, the log could say "attested" and the admission decision could say
  "unresolved" for the same name.

### Execution model (R8, AGENTS.md 3k.4)

In-process, one connection, no new thread, lock or file.

Components:

- **`attest_known_historical_migration_reconciliations`**, existing.
  Guarantees used: read-only; returns one attestation with a `status` per
  requested reviewed name. Closes M1, M5, F3.
- **PostgreSQL session advisory lock**, existing, already held. Closes the
  ordering of two runs.

Explicit assumptions, not covered by a component:

- Attestation at every start stays cheap. Measured above on the deployed
  database; the implementation repeats the measurement and states it.
- The deployed services log at INFO, so the INFO line is visible. The
  default is INFO (`atlas_brain/config.py:6143`). The implementation must
  confirm the deployed level and state it.

### Review Contract

- Acceptance criteria:
  - C1 (M1, M2). A ledger whose reported names are all attested: one INFO
    record naming each of them, no ERROR record for content integrity.
  - C2 (F4). A ledger with one reported name that has no reviewed record:
    that name is in an ERROR record starting "Migration content integrity
    mismatch:", and no INFO record names it.
  - C3 (M1, mixed). Attested names and an unreviewed name together: the
    INFO record names exactly the attested ones, the ERROR record names
    exactly the unreviewed one, and no name is in both or in neither.
  - C4 (F3). A reviewed name whose catalog evidence does not match its
    record: it is in the ERROR record, not the INFO record.
  - C5 (F1). Attestation raises with nothing pending: every reported name
    is in the ERROR record, the record says attestation failed, and the
    run returns without raising.
  - C6 (F2, I2). Attestation raises with a migration pending: the run
    raises `PendingMigrationContentIntegrityError` with today's message,
    and no pending migration is applied.
  - C7 (M5). In one run with a pending migration, attestation is performed
    once per report.
  - C8 (I2). The existing admission tests in
    `tests/test_migrations_runner.py` and the five repair test files pass
    unedited: `tests/test_b2b_campaign_partner_migration_repair.py`,
    `tests/test_b2b_company_signal_promotion_migration_repair.py`,
    `tests/test_b2b_watchlist_alert_events_migration_repair.py`,
    `tests/test_eom_public_onboarding_migration_repair.py`,
    `tests/test_presence_unknown_count_migration_repair.py`.
  - C9 (I3, I6). `tests/test_migration_content_integrity_preflight.py`
    passes unedited.
  - C10 (F5, M3). A clean ledger: neither record, and attestation is not
    called.
- boundary-probe: both error directions are C1 (settled name must not be an
  ERROR) and C2 and C4 (unsettled name must not be demoted). Mixed input is
  C3. Failure of the check itself is C5 and C6.
- How the tests observe this: the runner and the real attestation function
  against the same database harness the existing runner and repair tests
  use, which the implementation names in its plan. Assertions are on the
  log records and on which migrations were applied, not on call arguments.
  C7 is observed by counting catalog reads, or by a wrapper the test places
  around the attestation function under its own module name.
- Affected surfaces: the start-up log of every process that calls
  `run_migrations`: `atlas_brain/main.py`, `atlas_brain/main_eom.py`,
  `atlas_brain/mcp/invoicing_server.py`,
  `atlas_brain/mcp/invoicing_draft_writer_server.py`,
  `atlas_brain/mcp/crm_server.py`.
- Risk areas: a real mismatch demoted to INFO. Guarded by I1, F3, F4 and
  C2 to C4.
- Not covered: a schema change made outside the runner after attestation.
- Reviewer rules triggered: R2, R8.

### Restriction review

- restriction: none added. This slice lowers the level of one class of log
  record and raises nothing.
- reduction in visibility: attested names move from ERROR to INFO | need:
  an ERROR at every start that asks for nothing hides the one that does |
  kept narrow: only names the existing reviewed probes attest in this run;
  they are still named in the log every start.

### Mechanism

mechanism: the log is classified by the existing reviewed attestation, the
same result that gates pending migrations | strongest available at this
owner: that attestation is already the single named validator for these
names; a list in the logger, a level setting, or a filter on the log line
would each be a second, weaker source of truth | justified.

### Closure declarations

- **Places the runner logs the content report: CLOSED, ENUMERATED.**
  `__init__.py:725` and `:854`. Both follow M1 to M7.
- **Reviewed names: CLOSED, derived.** The set comes from the record
  tuples in `reconciliation.py`; this slice adds no name and no second
  list.
- **Other reporters of the same evidence: OPEN.** The preflight script
  still exits 2 and reports `unresolved_drift` when every name is
  attested. See Deferred.

### Boundary-change enumeration

One boundary moves: the level of the start-up record for an attested name,
ERROR to INFO. No admission rule, validator or limit changes.

### Deployed-config probing

The implementation confirms the log level of the deployed `atlas-api` and
invoicing MCP units, and re-runs the read-only preflight against the
deployed database to confirm all reported names still attest.

### Files touched

- `plans/PR-Migration-Integrity-Log-Split-Contract.md`

## Mechanism

A document. See the sections above for the mechanism the implementation must
use.

## Intentional

- **Attested names are still logged at every start.** They are history,
  not noise to delete. INFO keeps them on the record.
- **The ERROR text is kept.** Anything watching for it keeps working and
  now means "act".
- **Attestation moves to every run.** It is the only way the log can know
  which names are settled when nothing is pending, which is the normal
  start.
- **A failed attestation is loud but does not stop a start that works
  today.** The report comment at `__init__.py:195-197` sets that rule for
  this diagnostic; F1 keeps it.
- **The report object is not changed.** Other readers of it, including the
  preflight, keep their meaning.

## Deferred

- **Preflight script exit status.** It reports `unresolved_drift` and exits
  2 with every name attested. Whether a cutover preflight should pass in
  that state is a release-gate decision of its own.
- **The 333 legacy rows with no recorded hash.** Not an error today and not
  changed here.
- The other deferred items carried from #2612: on-loop normalizers in the
  input provider, ingestion diagnostics and sales brief; CPU cost of the
  FAQ build; concurrent encodes by the intent router; `graphiti-wrapper`
  revision; three failing tests in
  `tests/test_faq_deflection_paid_postgres_smoke.py` on `main`.

Parked hardening: none.

## Verification

- Every line reference above was read from `main` at `3da3996ee`.
- The counts, attestation statuses and timings above came from
  `scripts/check_migration_content_integrity.py` run read-only on
  2027-01-01.
- The plan gates pass for this file.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Migration-Integrity-Log-Split-Contract.md` | 331 |
| **Total** | **331** |
