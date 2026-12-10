# PR-Invoicing-Service-Dates-Writer

## Why this slice exists

Implements the contract `plans/PR-Invoicing-Service-Dates-Writer-Contract.md`
(#2588, accepted by the operator 2026-12-10): W1 to W4, criteria 18 (amended)
and 19 to 22, and the D5 text change.

The diff is over the 400-line soft cap. Code is about 170 lines and tests
about 310; the rest is this plan. W1 to W4 share one record path (the writer,
the run's two callers of it, and the result fields the notification reads),
so splitting them would ship a writer whose callers or failure reports do not
match it.

### Problem-derived contract

Checked against main `6ce07ce50`.

- Root causes:
  1. `mark_invoiced` overwrites both dates unconditionally
     (`atlas_brain/storage/repositories/customer_service.py:259-284` on main):
     an older month, or a concurrent writer that commits second, moves the
     dates backward.
  2. The run records the month only after the PDF and the send
     (`atlas_brain/autonomous/tasks/monthly_invoice_generation.py:532-542` on
     main), so a failure or crash in between leaves a created invoice
     unrecorded.
  3. A rerun meets the run's own invoice at the same-source check and skips
     without recording (`:350-361` on main), so nothing ever repairs an
     unrecorded month.
  4. A failed create goes into `details` with no `invoice_number` (`:450` on
     main), and `_build_notification_lines` reads `d['invoice_number']` on
     every entry (`:610` on main), so a run with one created and one failed
     invoice raises `KeyError`. A run whose only outcome is a failed create
     returns "No invoices generated" (`:561-569` on main).
- The correct fix must touch the writer (one conditional UPDATE that derives
  both dates from the billed month), the run's record point and its
  same-source skip, the result shape for failures and the notification, and
  the D5 text that said a rerun does not repair the dates.
- Must not change: any tool's name, parameters or result shape, the run's
  billing, dedup or send decisions, or the database schema.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 6

1. `atlas_brain/storage/repositories/customer_service.py`: W1,
   `mark_invoiced(service_id, billing_period)` (`:260`), conditional at
   `:293`.
2. `atlas_brain/autonomous/tasks/monthly_invoice_generation.py`: W2 (record
   right after create, `:479`), W3 (record on the run's own same-source hit,
   `:369`), W4 (`create_failed_details` at `:466`, the skip condition at
   `:582`, notification sections at `:671` and `:681`), and the shared helper
   `_record_billed_month` (`:608`). `_next_month_first` is removed with its
   only caller.
3. `atlas_brain/mcp/invoicing_server.py`: the D5 text in `list_services`
   (`:1718`).
4. `tests/test_legacy_monthly_autoinvoice_writer_harness.py`: criteria 18
   (amended) and 19 to 22, armed real-database harness.
5. `tests/test_invoicing_mcp_read_model.py`: criterion 18's text check.
6. This plan.

### Review Contract

- Acceptance criteria (contract numbering):
  - **18, amended.** `test_skipped_month_leaves_service_dates_unchanged`
    (`tests/test_legacy_monthly_autoinvoice_writer_harness.py:781`) keeps the
    three skip paths. Failed creates are counted from
    `create_failed_details`. Its unrecorded path moves to 20 and 21. The text
    check: `D2_PHRASES["list_services"]` gains "never move backward"
    (`tests/test_invoicing_mcp_read_model.py:1149`), and
    `test_list_services_no_longer_says_a_rerun_cannot_repair` (`:1172`)
    asserts "rerun does not repair" is gone and "a rerun of that month" is
    present, on both servers that publish the tool.
  - **19, W1.** `test_writer_records_a_month_and_never_moves_the_dates_back`
    (`:814`): from null, April sets 04-30 and 05-01; April again, then March,
    change nothing, `updated_at` included; December sets 12-31 and
    2027-01-01; any day in February 2028 sets 02-29 and 03-01; 9999-12
    raises before any write. `test_concurrent_writers_keep_the_later_month`
    (`:868`): the real writer records one month inside a transaction held on
    a second connection; the other month's writer waits on the row lock
    (detected in `pg_locks`); after commit the dates are April in both
    orders, and when April was held the waiter left `updated_at` alone.
  - **20, W2.** `test_run_records_the_month_right_after_creating_the_invoice`
    (`:923`): a PDF renderer that stops the run leaves the invoice and April
    recorded. With the date update refused by a trigger, the invoice exists,
    the dates stay at March, and `dates_not_recorded_details` names the
    service and month.
  - **21, W3.** `test_rerun_records_the_month_for_the_runs_own_invoice`
    (`:967`): a still-refused rerun reports the record again; once the
    trigger is dropped, a rerun records April with no new invoice and one
    dedup skip. Control: an `mcp_tool` invoice with the same `source_ref`
    records nothing.
  - **22, W4.** `test_failures_are_reported_not_skipped` (`:1023`): a run
    whose only invoice is refused returns its result with the failure listed;
    `_build_notification_lines` on that result, on a created-plus-failed
    result, and on a failed-record result names each failure without raising.
- Mutation runs, each applied, run against the armed harness or the
  read-model test, and restored (diffstat compared before and after):

  | Mutant | Result |
  |---|---|
  | M1: unconditional UPDATE | 19 fails (both tests) |
  | M2: null branch dropped | 19 and the billed-case test fail |
  | M3: `<` becomes `<=` | 19 fails (the second April) |
  | M4: next date = last day | 18 to 21 fail |
  | M5: record moved back after the send | 20 fails |
  | M6: no record on the same-source hit | 21 fails |
  | M7: same-source record ignores `source` | 21 fails (the control) |
  | M8: failed create no longer blocks the skip | 22 fails |
  | M9: failed create also appended to `details` | 22 fails (`KeyError`) |
  | M10: no "INVOICE NOT CREATED" section | 22 fails |
  | M11: no "SERVICE DATES NOT RECORDED" section | 22 fails |
  | M12: failed record not reported | 20, 21, 22 fail |
  | M13: the old "rerun does not repair" sentence back | 18 text fails |
  | M14: the "never move backward" sentence removed | 14 fails |

  No mutant survived.
- Reachability: the run, the writer and the notification builder are the
  real ones; only calendar, CRM, PDF rendering and email are stubbed, as in
  the harness's billed-case test.
- Affected surfaces: the monthly run's result dict (two new lists) and its
  notification text; the `list_services` description on the write and
  read-only servers.
- Risk areas: the next scheduled run (2027-01-01) is the first live use.
  A client that cached the old description keeps it until it reconnects.
- Reviewer rules triggered: R1, R2, R3 (invoicing), R5
  (`atlas_brain/mcp/**`), R6 (the record is a best-effort secondary write
  after the create, and its failures are reported, not swallowed), R8 (the
  conditional record).

### Deployed-config probing

N/A: no config key changes. The scheduler process (`atlas-api.service`) runs
the new writer and run only after an operator-approved restart; 8060 and
8065 publish the new D5 text after theirs.

### Files touched

- `atlas_brain/autonomous/tasks/monthly_invoice_generation.py`
- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/storage/repositories/customer_service.py`
- `plans/PR-Invoicing-Service-Dates-Writer.md`
- `tests/test_invoicing_mcp_read_model.py`
- `tests/test_legacy_monthly_autoinvoice_writer_harness.py`

## Mechanism

- **W1.** One `UPDATE ... WHERE id = $1 AND (last_invoiced_at IS NULL OR
  last_invoiced_at < $2)`. Both dates come from the billed month in the
  writer (`monthrange` for the last day, plus one day), so callers can no
  longer pass dates that disagree. Under READ COMMITTED, a writer blocked on
  the row lock re-evaluates the WHERE against the committed row, so the later
  month wins in either commit order; the concurrency test proves both orders
  on a real server.
- **W2 and W3.** One helper, `_record_billed_month`, records every service in
  the bundle and turns each failure into a `dates_not_recorded_details`
  entry. The run calls it right after `invoices_created` is counted, and on a
  same-source hit whose invoice has `source == 'monthly_auto'`. The
  same-source call sits outside the lookup's `try`, so a helper error cannot
  fall through to a second create.
- **W4.** Failed creates go to their own list, so `details` holds only
  created invoices and the notification's per-invoice line needs no guard.
- `mechanism: a conditional UPDATE evaluated by the database under the row
  lock | strongest available without a migration (a CHECK constraint waits on
  #2476, as the contract records) | justified`.
- `restriction: the same-source record applies only to source monthly_auto |
  other writers set source_ref too, and recording their invoice would claim
  the run billed the month | kept`.

## Intentional

- **A same-source hit records even if that invoice was later voided.** W2
  recorded the month when the run created it; W3 repairs only what W2 would
  have written.
- **A failed record does not stop the PDF or the send.** The invoice is real
  once created; the failure is reported and the next run repairs it.
- **The skip condition checks only `create_failed_details`.** A failed record
  happens after a create (`invoices_created` > 0) or on a same-source hit
  (`invoices_skipped_dedup` > 0), so such a run never reaches the "No invoices
  generated" skip.
- **9999-12 raises Python's own `OverflowError`.** The run cannot reach it:
  `_parse_billing_month_override` rejects that month. The contract names no
  error type, and the test pins the behavior.
- **Criterion 20 stops the run inside the PDF step** rather than reading the
  row from the renderer: the renderer is synchronous and cannot query the
  database inside the running event loop. The contract was corrected to this
  wording at `d41001e77` before this code.

## Deferred

- From the contract: a database CHECK that the two dates agree (after
  #2476 unblocks migrations), and a view of unbilled work.
- The restarts of `atlas-api.service`, 8060 and 8065, and a connector
  refresh where a client caches descriptions: operator steps.
- Parked hardening: none.

## Verification

- The writer harness, armed, on a throwaway cluster at the only target it
  admits (127.0.0.1:5432, `atlas_receivables_test`): the whole file.
- `tests/test_invoicing_mcp_read_model.py` with
  `ATLAS_RECEIVABLES_TEST_DATABASE_URL` on the same throwaway cluster.
- `tests/test_monthly_invoice_generation_cross_pipeline_dedup.py` (all
  fakes, no database).
- `tests/test_monthly_invoice_generation.py` is left out: it calls
  `init_database()` against the configured database. Its notification tests
  build result dicts by hand, and the builder reads the new lists with
  `.get(..., [])`, so they are unaffected.
- The mutation runs above.
- A non-ASCII scan of the five changed Python files found none.
- A private-data scan of the diff found no customer names, invoice numbers
  or amounts.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/autonomous/tasks/monthly_invoice_generation.py` | 126 |
| `atlas_brain/mcp/invoicing_server.py` | 10 |
| `atlas_brain/storage/repositories/customer_service.py` | 33 |
| `plans/PR-Invoicing-Service-Dates-Writer.md` | 227 |
| `tests/test_invoicing_mcp_read_model.py` | 10 |
| `tests/test_legacy_monthly_autoinvoice_writer_harness.py` | 297 |
| **Total** | **703** |
