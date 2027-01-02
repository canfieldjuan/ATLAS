# PR-Migration-Preflight-Attested-Verdict-Contract

## Why this slice exists

The read-only migration preflight exits 2 on the deployed database on every
run, and always will. The eight names it reports are reviewed history and
all eight attest, so the runner admits pending migrations there. An exit
status that is always 2 cannot tell an operator, or a rollout script, that a
new unreviewed discrepancy has appeared. Today that takes reading eight JSON
entries by hand and comparing them with two name lists.

This document is the contract only. It changes no code. Implementation starts
after the operator accepts it.

### Problem-derived contract

Read from the code on `main` at `49d61f3ed`:

- `_status` in `scripts/check_migration_content_integrity.py:79-84` returns
  `unresolved_drift` and exit 2 whenever the report has any mismatched or
  missing-source name. It never looks at attestation evidence.
- `run_migration_content_integrity_preflight` (`:150-173`) does compute the
  evidence when `--attest-known-reconciliations` is passed. It attaches the
  entries to the payload and then calls `_report_payload`, which calls
  `_status` on the report alone. The evidence has no effect on the status or
  the exit code.
- The script selects attestation candidates itself (`:162-171`): reported
  names that are also known reconciliation names.
- The runner makes the same selection and then decides admission in
  `atlas_brain/storage/migrations/__init__.py`:
  `_attest_migration_content_evidence` (`:243`) builds the attested sets, and
  `_unattested_migration_content_evidence` (`:301-317`) returns the reported
  names that are not in them. A pending migration is refused only when that
  result is non-empty, or when attestation itself failed (`:372-383`).
- So the preflight and the runner answer the same question with two separate
  pieces of code, and on a fully attested database they disagree: the runner
  proceeds, the preflight exits 2.
- The runbook states the current behavior as deliberate
  (`docs/MIGRATION_CONTENT_INTEGRITY_RUNBOOK.md:41-45`): "The preflight still
  exits 2 to preserve forensic truth; do not treat exit 2 alone as approval."
- Nothing reads the exit code automatically. The script is named only in the
  runbook, its tests, plan documents and a CI path filter
  (`.github/workflows/atlas_migrations_runner_checks.yml:12`, `:27`).

Observed on the deployed database on 2027-01-01, with
`--expected-target 'host=localhost, port=5433, db=atlas'
--attest-known-reconciliations`: process exit 2, `status`
`unresolved_drift`, counts verified 13, legacy_unverified 333, mismatched 2,
missing_source 6. Eight evidence entries, every one `attested`, and no
reported name without an entry.

What a correct fix must do, from the problem alone:

1. Make the preflight's verdict the runner's verdict, by having both call one
   function. Two copies will drift.
2. Let the exit status separate "only reviewed, currently attested history"
   from "something the reviewed records do not cover".
3. Keep every raw fact visible. Attested history is still not verified
   source, and the output must keep saying so.
4. Change nothing when attestation was not requested. Without the evidence
   there is no basis for a different verdict.

## Scope (this PR)

Ownership lane: eom/migration-content-integrity
Slice phase: Production hardening
Max files: 1

This PR adds this contract file only.

### Terms

- **Reported name**: a migration name in the report's `mismatched` or
  `missing_source` list.
- **Attested name**: a reported name whose reconciliation evidence entry,
  produced in this run, has `status` equal to `attested`.
- **Unattested name**: any other reported name. This includes a name with no
  reviewed record, and a name whose entry has any other status
  (`not_attested`, `recovery_required`, `schema_binding_required`).
- **Attested run**: a run with `--attest-known-reconciliations`.

### Behavior

- **V1.** A run without `--attest-known-reconciliations` behaves exactly as
  today: status, exit code and payload are unchanged.
- **V2.** An attested run with no reported names behaves exactly as today:
  `verified` or `legacy_unverified`, exit 0.
- **V3.** An attested run where every reported name is attested reports
  `status` `attested_drift` and exits 0.
- **V4.** An attested run with at least one unattested name reports
  `unresolved_drift` and exits 2.
- **V5.** Every attested run's payload carries an `admission` object:
  `{"attested": {"mismatched": [...], "missing_source": [...]},
  "unattested": {"mismatched": [...], "missing_source": [...]}}`. Each
  reported name appears in exactly one of the four lists, in report order.
- **V6.** `report`, `counts`, `check_completed` and `database_target` are
  unchanged in every run. An attested name stays in `report.mismatched` or
  `report.missing_source`. `known_reconciliation_evidence` keeps its shape
  and holds one entry per name the shared function probed; it differs from
  today only in case F6.
- **V7.** The attested and unattested lists come from the same function the
  runner uses to admit a pending migration. The script keeps no candidate
  selection or status comparison of its own.
- **V8.** The runbook's interpretation step and the script's exit-status
  docstring describe V1 to V5.

### Invariants

- **I1.** An attested run exits 0 if and only if the runner, given the same
  report and the same evidence, would not refuse a pending migration for
  content evidence.
- **I2.** The `exit_code` field equals the process exit status.
- **I3.** The script stays read-only: one read-only transaction, no runner
  call, no ledger write.
- **I4.** `attested_drift` is never reported with an empty reported set, and
  never by a run without the flag.
- **I5.** `verified` keeps its meaning. A database with any reported name is
  never `verified`.
- **I6.** An evidence entry counts only when its status is exactly
  `attested`.

### Failure cases

- **F1.** Attestation raises. The run ends `could_not_determine`, exit 3, as
  today. The runner turns the same failure into a refusal; both stop.
- **F2.** A reported name has no reviewed record. It is unattested, so V4
  applies, and it is listed under `admission.unattested`.
- **F3.** One of several reported names is not attested. V4 applies. The
  attested ones are still listed under `admission.attested`.
- **F4.** Target confirmation is missing or wrong. Exit 3 before any
  connection, as today.
- **F6.** A reported name whose only reviewed record is for the other
  category: mismatched with a missing-source record, or the reverse. The
  runner selects candidates per category (`__init__.py:268-276`) and does not
  probe it. The script today selects from the combined set
  (`check_migration_content_integrity.py:167-169`), probes it and prints an
  entry the runner would ignore. Under this contract the script follows the
  runner: no evidence entry, the name under `admission.unattested`, exit 2.
- **F5.** A reviewed record exists for a name that is not reported. It is not
  probed and does not appear in `admission`, as today.

### Concurrency

The report and the evidence are read inside one read-only transaction, as
today. The script does not take the runner's advisory lock, so the output is
a point-in-time receipt, not a reservation: a migration applied after the
script exits is not reflected. This is unchanged. The runner re-evaluates
under its lock at apply time.

### Execution model (R8, AGENTS.md 3k.4)

One operator process, one connection, one transaction. No background work,
no retries, no shared state between runs.

### Review Contract

- **C1.** Attested run, one mismatched name and one missing-source name, both
  attested: status `attested_drift`, exit 0, both names under
  `admission.attested`, both still in `report`.
- **C2.** Same fixture, one entry made `not_attested`: `unresolved_drift`,
  exit 2, that name under `admission.unattested`, the other under
  `admission.attested`.
- **C3.** A reported name with no reviewed record next to an attested one:
  exit 2, and the unknown name under `admission.unattested`.
- **C4.** Each non-attested status (`not_attested`, `recovery_required`,
  `schema_binding_required`) yields exit 2.
- **C5.** The same fixture as C1 without the flag: `unresolved_drift`, exit
  2, no `admission` key, no evidence key.
- **C6.** No reported names, with the flag: status and exit as today, and all
  four `admission` lists empty.
- **C7.** For the fixtures of C1 to C4, the runner's admission check on the
  same report and evidence refuses exactly when the script exits 2. This
  test calls both, with no first-party function patched.
- **C8.** Attestation raising yields exit 3 and `could_not_determine`.
- **C9.** `exit_code` equals the returned code in C1 to C6 and C8.
- **C10.** Mutants: ignoring the evidence fails C1; treating any entry as
  attested fails C2 and C4; dropping unknown names fails C3; applying the
  verdict without the flag fails C5.
- **C11.** F6: a name reported as mismatched that has only a missing-source
  record: exit 2, the name under `admission.unattested.mismatched`, and no
  evidence entry for it. Mutant: selecting candidates from the combined set
  fails this test. Measured on 2027-01-02 with the real probes: each of the
  five missing-source probes tried (382, 022b, 067, 297, 272) returns
  `not_attested` for a name whose ledger row has a digest, so F6 changes
  only the evidence listing, never a verdict.

Tests use the file's existing fixture connections. No first-party function is
patched, and no assertion is made on a mock's call arguments.

### Restriction review

restriction: a fully attested database always exits 2 | the stated need is
"forensic truth", that attested history must not look verified | corrected.
The status word `attested_drift`, the unchanged `report` lists and the
evidence entries carry that truth. The exit status is needed for something
else: telling reviewed history from a new discrepancy. Kept: exit 2 without
the flag, exit 2 for any unattested name, exit 3 when attestation cannot be
determined.

### Mechanism

mechanism: one verdict function shared by runner and script | the strongest
available at this owner, since a second copy is a proxy for the first |
justified. Statuses stay a closed set compared by equality.

### Closure declarations

The verdict function is the only place that decides attested versus
unattested. Every status that is not `attested` falls on the unattested
side by construction, including a status added later.

### Boundary-change enumeration

- Exit status of an attested run on a fully attested database: 2 becomes 0.
- New `status` value `attested_drift`.
- New payload key `admission` on attested runs.

### Deployed-config probing

The deployed database is in the V3 state today (see the observation above).
After implementation the same command is expected to exit 0 with
`attested_drift` and eight names under `admission.attested`.

### Files touched

- `plans/PR-Migration-Preflight-Attested-Verdict-Contract.md`

## Mechanism

Documentation only. The implementation PR will move the verdict into one
public function in the migrations package, call it from the runner and from
the script, and update the runbook and tests.

## Intentional

- **Exit 0 for attested history reverses a written decision.** The runbook
  says exit 2 is kept on purpose. This contract changes that, for the reason
  in the restriction review. It is the one decision here that is the
  operator's to confirm.
- **No new exit code.** A fourth code would keep attested history non-zero
  and still block any `&&` chain on this database for good.
- **No change without the flag.** A run that did not gather evidence cannot
  claim anything is attested.
- **The script does not swallow an attestation failure.** The runner logs
  and refuses; the script reports it could not determine the state.

## Deferred

- A repeatable-read snapshot for the report and the evidence.
- The legacy ledger rows with no recorded hash.
- Carried from #2612: on-loop normalizers in the input provider, ingestion
  diagnostics and sales brief; CPU cost of the FAQ build; concurrent
  encodes by the intent router; `graphiti-wrapper` revision; three failing
  tests in `tests/test_faq_deflection_paid_postgres_smoke.py` on `main`.

Parked hardening: none.

## Verification

This PR is Markdown only. The observation in the problem-derived contract was
re-run read-only against the deployed database on 2027-01-01.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Migration-Preflight-Attested-Verdict-Contract.md` | 268 |
| **Total** | **268** |
