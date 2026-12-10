# PR-Invoicing-Service-Dates-Writer-Contract

## Why this slice exists

An amendment to the accepted contracts
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575) and
`plans/PR-Invoicing-MCP-Tool-Text-Contract.md` (#2584). It adds writer
behaviors W1 to W4, amends D5's text and criterion 18, and adds criteria 19
to 22. The operator asked for it on 2026-12-10 ("Draft the contract"). Its
implementation needs the operator's acceptance first.

#2584 deferred two flaws in the writer of the service dates
(`last_invoiced_at`, `next_invoice_date`), and D5 had to describe them to
models:
- a run for an older month moves both dates backward;
- a failed date update is never repaired.

Checking those against main (6ce07ce50) found two more, on the same path:
- the update happens after the PDF and the send, so the window for a failure
  is wider than it needs to be;
- a month that fails is not reported. One failed invoice drops the whole run
  notification.

### Problem-derived contract

1. **The writer overwrites unconditionally.**
   - `mark_invoiced` (`atlas_brain/storage/repositories/customer_service.py:259-284`)
     sets both dates from two arguments in one plain UPDATE (`:268-280`).
   - A run with the `billing_month` override for an older month
     (`atlas_brain/autonomous/tasks/monthly_invoice_generation.py:94-104`)
     records that month over a later one. The months in between then read
     as not billed.
   - The two dates are passed separately, so nothing at the writer keeps
     `next_invoice_date` the day after `last_invoiced_at`.
   - It is the only writer. `create` leaves both null, `update`'s allowlist
     omits them (`customer_service.py:198-202`), and they are plain `DATE`
     columns (`atlas_brain/storage/migrations/048_customer_services.sql:24-25`).
2. **The record comes late, and a rerun never repairs it.**
   - The run creates the invoice (`monthly_invoice_generation.py:429-451`),
     renders and saves the PDF (`:464-486`), sends it unless in review mode
     (`:488-530`), and only then records the month (`:532-542`). A failure
     there is logged and dropped (`:541-542`). A crash in the PDF or send
     steps leaves the invoice with no record.
   - A rerun of the month finds the invoice by its source reference and
     skips it (`:349-359`) without recording anything. #2587's criterion 18
     asserts exactly that
     (`tests/test_legacy_monthly_autoinvoice_writer_harness.py:794-814`).
3. **Failures are not reported.**
   - A failed create adds a detail with `customer` and `error` only
     (`monthly_invoice_generation.py:448-451`).
   - The notification builder reads `invoice_number` from every detail
     (`:608-610`). A local run on 2026-12-10 of `_build_notification_lines`
     with one created and one failed detail raised `KeyError:
     'invoice_number'`. `_send_notification` catches it and logs a warning
     (`:675-676`), so the whole summary is lost.
   - A run whose only outcome is a failure returns "No invoices generated"
     (`:561-569`) and drops the details.
   - A failed date record appears nowhere in the result.
4. **D5's text describes the flaws.** `list_services`
   (`atlas_brain/mcp/invoicing_server.py:1707-1732`) says a rerun does not
   repair the dates (`:1721-1723`). The fix must change that text with the
   writer.

Live state: on 2026-12-10, a read-only `list_services` call showed every
active service with recorded dates at the latest finished month. No row
needs repair today, and no backfill is planned.

The correct fix must touch:
1. The writer. It takes the billed month, derives both dates, and never
   moves them backward.
2. The run. It records the month right after it creates the invoice, and it
   records the month again when it finds its own invoice on a rerun.
3. The run's result and notification. They report every failed month and
   every failed record.
4. D5's text and criterion 18.

Must not change:
- What the run bills, its dedup checks, the invoice's contents, or sending.
- A month the run skips moves neither date. That covers the no-events skip,
  the month invoiced another way, and a failed create.
- Any tool's name, inputs or output. Only `list_services`' description text
  changes.
- The schema. No migration: #2476 blocks new migrations on the live
  database until the H-18 evidence is reconciled, and none is needed.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 1

Contract only, no runtime change. One implementation slice follows, citing
this document as the accepted contract.

### Behavior (the amendment)

- **W1. The dates never move backward, and they always agree.**
  - The writer takes the billed month, not two dates. It sets
    `last_invoiced_at` to that month's last day and `next_invoice_date` to
    the first day of the month after it.
  - It is one conditional UPDATE. It applies only when `last_invoiced_at` is
    null or earlier than the new value.
  - Otherwise it changes nothing, `updated_at` included. Billing an older
    month still creates its invoice, and the later record stays.
- **W2. The run records the month right after creating the invoice.**
  - For every service in the customer's bundle, the record follows a
    successful create, before the PDF and before any send.
  - A failed record does not undo or block the invoice. The invoice stands,
    and W4 reports the service.
- **W3. A rerun records the month for the run's own invoice.**
  - The same-source check (`:349-359`) can find an existing invoice. When it
    has this bundle's source reference and source `monthly_auto`, the run
    records the month for the bundle's services, then skips as it does
    today. W1 makes this a no-op when the month or a later one is recorded.
  - An invoice found by the cross-pipeline check (`:374-401`) records
    nothing, as today. It bills the customer, not these services.
- **W4. Failures are reported.**
  - The run's result lists each failed create (customer, error) and each
    failed record (customer, service, month, error).
  - The notification has a section for each list. It renders any mix of
    outcomes without raising.
  - A run with any failure returns its result and notifies. It is not
    reported as "No invoices generated".
- **D5, amended.** `list_services`' description states, at minimum:
  - `last_invoiced_at`: the last day of the latest month the run recorded as
    billed. It is null if the run has recorded none.
  - The dates never move backward. Billing an older month leaves a later
    record in place.
  - The run records a month right after creating its invoice. If that
    record fails, the run reports it. The dates then stay behind until a
    rerun of that month or a later billed month records it.
  - The sentence that a rerun does not repair the dates is removed.
  - Everything else in D5 stays: the skip paths, "not proof of an invoice",
    and answering from the customer's invoices.

### Invariants

- **I1.** `last_invoiced_at` is null or the last day of a month.
  `next_invoice_date` is null exactly when `last_invoiced_at` is null, and
  otherwise is the day after it.
- **I2.** `last_invoiced_at` never decreases.
- **I3.** After a run for month M, every service in a bundle whose
  `monthly_auto` invoice for M exists has `last_invoiced_at` on or after M's
  last day, unless the run reports that service's record as failed.

### Failure cases

- **F1.** The record fails after the create (W2). The invoice stands, the
  run reports the service, and a rerun of M records it (W3).
- **F2.** The record fails on a rerun (W3). Reported, and the next rerun
  tries again.
- **F3.** The create fails. Nothing is recorded, as today, and the run
  reports it (W4).
- **F4.** An older month is billed by override. The invoice is created, and
  the dates stay at the later month (W1).
- **F5.** The process dies between the create and the record. Nothing is
  reported, and a rerun of M records it (W3). This window is smaller than
  today's, because the record now comes before the PDF and the send.

### Concurrency

- Two writers for the same service run one conditional UPDATE each. The
  second waits on the row lock. Under READ COMMITTED, Postgres then checks
  its condition again against the committed row. So the later month wins
  in either order.
- Two runs for the same month: the dedup checks and the migration 385 index
  are unchanged. The second record is a no-op under W1.

### Review Contract

This PR is reviewed as a contract: is each new behavior decidable, and is
each criterion able to settle it?
- Acceptance criteria, continuing #2584's numbering. All run in the
  real-Postgres writer harness, against the real repositories, with
  failures raised by database triggers (`:637-648`):
  - **18, amended.** The three skip paths in
    `test_skipped_month_leaves_service_dates_unchanged` stay as they are.
    Its unrecorded path moves to criteria 20 and 21. The text check gains
    "never move backward" for `list_services`, and it asserts that "rerun
    does not repair" no longer appears on either server.
  - **19, W1.**
    - From null, recording April sets 04-30 and 05-01.
    - Recording April again, then March, changes nothing, `updated_at`
      included.
    - December sets 12-31 and January 1 of the next year. February 2028
      sets 02-29 and 03-01.
    - Concurrency: another transaction holds the row and records April. The
      writer for March waits, and after the commit it changes nothing.
      Reversed (March held, April waiting), the result is April.
    - Mutations, run and restored: an unconditional UPDATE fails the March
      and concurrency cases. Dropping the null branch fails the from-null
      case. Using `<=` fails the second April case: an equal month passes
      `<=`, so only that case tells the two apart.
  - **20, W2.**
    - The harness's PDF renderer stops the run when called, as a crash in
      the PDF step would. The invoice exists and April is already recorded.
      (The renderer is synchronous, so it cannot read the database inside
      the running event loop; stopping the run there shows the same order.)
    - With the date update refused, the invoice still exists, the run
      reports it created, the dates stay at March, and the result lists the
      service's failed record.
    - Mutation: moving the record back after the send fails the stopped
      run's check.
  - **21, W3.**
    - After criterion 20's refused record, the trigger is dropped and the
      month rerun. No new invoice appears, the dates are April, and the run
      reports one dedup skip.
    - Control: an invoice with the same source reference but source
      `mcp_tool` leads to no record.
    - Mutations: removing W3 fails the rerun case. Removing the source check
      fails the control.
  - **22, W4.**
    - A run whose only customer's invoice is refused returns its result, not
      a skip, with the failure listed.
    - `_build_notification_lines`, applied to that real result and to one
      with a created and a failed invoice, returns lines naming each
      failure without raising. Before the fix, the mixed case raises
      `KeyError`.
    - A failed record from criterion 20 also appears in the lines.
- Reachability: every criterion runs `run()` or the repository against a
  disposable schema, as the scheduled task does. None asserts a fake's call
  arguments.
- Affected surfaces (this PR): `plans/` only.
- Risk areas:
  - a record that moves the dates backward or leaves them disagreeing;
  - a record failure that blocks or undoes billing;
  - a failure that goes unreported.
- Reviewer rules triggered: R14. The implementation slice triggers R1, R2,
  R3 (invoicing), R5 (`atlas_brain/mcp/**`) and R8 (the conditional record).

### Restriction review

- **The dates never move backward.**
  - Excludes recording an older month over a later one.
  - Need: an override run for an older month would make billed months read
    as unbilled.
  - Cost: nothing billed is lost, because the invoice is still created.
    Kept.
- **W3 records only for the run's own invoice** (source `monthly_auto` and
  this bundle's source reference).
  - Need: three writers set `source_ref` (the run at `:350`, the draft
    writer at `atlas_brain/mcp/invoicing_draft_writer_server.py:288-290`,
    and commercial billing approvals at
    `atlas_brain/services/commercial_billing_approvals.py:219`). The lookup
    does not filter by source
    (`atlas_brain/storage/repositories/invoice.py:746-760`). Only the run's
    own invoice shows that the run billed these services.
  - Cost: it excludes no real case. Kept.
- **Corrected out: blocking the invoice when its record fails.**
  - One transaction for the create and the record would make that
    divergence impossible. It would also make a bill depend on an
    informational write: no code decides anything from these dates, and
    D5 tells readers they are not proof.
  - W2 to W4 keep the bill and report the record. Not imposed.

### Mechanism

- **W1:** one conditional UPDATE at the single writer, where the database
  checks the condition atomically.
  - Stronger: a CHECK constraint, or a generated `next_invoice_date`. Both
    need a migration, which #2476 blocks on the live database.
  - Missed input class: a direct SQL write outside the repository. None
    exists in the code (Problem 1).
  - Deferred: the constraint, after #2476.
- **W2 and W3:** the strongest option, one transaction, is rejected under
  the restriction review. W1 makes the record idempotent and ordered, and W3
  makes reruns converge.
  - Missed input class: F5, a crash between the create and the record,
    until a rerun.
  - Tested on both sides: the invoice survives a refused record
    (criterion 20), and a rerun repairs it (criterion 21).

### Closure declarations

- **Writers of the two dates: CLOSED, ENUMERATED.** There is one writer,
  `customer_service.py:268-280`. `create` and `update` cannot set the
  dates. The implementation keeps one writer.
- **Paths where the run's own invoice for M exists after the run:**
  - created (W2);
  - found by source reference (W3).

  Not covered: the run's own invoice found through the cross-pipeline check
  after the bundle changed. It covered a different set of services, which
  the run would have to parse out of the stored reference. It needs a
  failed record and a changed bundle in the same month. D5's "not proof"
  covers it.

### Files touched

- `plans/PR-Invoicing-Service-Dates-Writer-Contract.md`

## Mechanism

The implementation slice:
- changes `mark_invoiced` to take the billed month and to run the
  conditional UPDATE (W1);
- in the run, moves the record to right after the create, adds the record
  on the same-source skip, and adds the two failure lists, the
  notification sections and the skip condition (W2 to W4);
- rewrites the `list_services` docstring sentence (D5);
- adds criteria 19 to 22 and amends criterion 18 in
  `tests/test_legacy_monthly_autoinvoice_writer_harness.py`, with the
  phrases in `tests/test_invoicing_mcp_read_model.py`;
- requires a restart of the process that runs the monthly task and of
  8060, 8065 and 8072, plus a connector refresh where a client caches
  descriptions. Both are operator steps. The next scheduled run is
  2027-01-01.

## Intentional

- **Keep the bill.** A failed record never stops an invoice (Restriction
  review).
- **No migration.** The writer enforces I1 and I2. The constraint waits for
  #2476.
- **No backfill.** Live dates were current on 2026-12-10.

## Deferred

- A CHECK constraint for I1, after #2476.
- Recording on the cross-pipeline path after a bundle change (Closure
  declarations).
- A view of unbilled work. It is still the operator's product decision,
  from #2584.
- The implementation, after acceptance.

Parked hardening: none.

## Verification

- A private-data scan of this file found no customer names, invoice numbers
  or amounts.
- The `KeyError` cited in Problem 3 came from a local run of
  `_build_notification_lines` on main (6ce07ce50), with no database.
- The live-state note came from a read-only `list_services` call on
  2026-12-10.
- `bash scripts/push_pr.sh` runs the managed local review.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Invoicing-Service-Dates-Writer-Contract.md` | 343 |
| **Total** | **343** |
