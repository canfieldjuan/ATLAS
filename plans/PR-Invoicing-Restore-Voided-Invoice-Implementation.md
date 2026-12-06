# PR-Invoicing-Restore-Voided-Invoice-Implementation

## Why this slice exists

This implements the accepted contract `plans/PR-Invoicing-Restore-Voided-Invoice.md`
(PR 2564, operator acceptance on 2026-12-06: "Yes, I accept"). In Atlas a void
was one-way. Invoices that had been emailed from Gmail while Atlas still showed
them as `draft` were voided as unsent placeholders, and their customers'
payments now have no invoice to apply to. The contract specifies one audited
operation that returns a void invoice to its post-send state, bound to Gmail
Sent evidence.

This is the second of two stacked PRs, based on #2566. #2566 moves the three
rules restore must reuse into shared helpers, with no behavior change:
- `_price_lines`;
- `_CONTACT_PERIOD_CLAIM_SQL`;
- `_LEGACY_PERIOD_GUARD_READY_SQL` and `_is_quarantined_legacy_recurring`.

This PR adds only the restore feature on top.

Diff budget: this PR is over the 400-line soft cap, and over the contract's
own estimate of 420 to 480 lines.
- The Gmail evidence read repeats the structural checks the existing Sent
  lookup makes.
- The tests cover both sides of every refusal, through the real repository.
- Splitting the transport method, the repository operation and the tool would
  ship code with no caller, which the contract ruled out. The helper
  extraction is the part that could be split, and it was, into #2566.

### Problem-derived contract

- Root cause, from the accepted contract:
  - no owner operation returns a void invoice to its real state;
  - the upstream cause, `draft` not meaning unsent, is ATLAS issue 2565.
- Correct fix must touch: one repository operation in one row-locked
  transaction, Gmail Sent evidence read through the Gmail API, the existing
  duplicate protections, an optional corrected line set, and one write-MCP
  tool. That is contract Scope items 1 to 3.
- Must not change:
  - `mark_void` and every existing status transition;
  - the Sent-mail reconciler;
  - receivables allocation rules;
  - the read-only server;
  - customer email;
  - the recurring writers.

## Scope (this PR)

Ownership lane: eom/invoicing-mcp
Slice phase: Vertical slice

1. `GmailTransport.get_sent_message_evidence` (`atlas_brain/tools/gmail.py`):
   - makes one `messages.get` call with `format=full` and a partial-response
     `fields` mask: ids, labels, internal date, headers, and part file names
     three levels deep, with no body data;
   - checks that the message is in Sent, that the id is consistent, and that
     the timestamp is digits;
   - returns Subject, To, Cc, Message-ID and the attachment file names.
2. `InvoiceRepository.restore_voided_invoice`
   (`atlas_brain/storage/repositories/invoice.py`) runs the contract's
   transaction. Its refusals are raised as `InvoiceRestoreError(code)`.
3. `ReceivablesService.recalculate_invoices_in_transaction`
   (`atlas_brain/services/receivables.py`) is a public wrapper over the
   existing balance and status rule, for a caller already inside a
   transaction.
4. MCP tool `restore_voided_invoice` (`atlas_brain/mcp/invoicing_server.py`)
   runs on the write server only. Its logic is in
   `_restore_voided_invoice_with_dependencies`, and Gmail is reached through
   the `_sent_evidence_transport` seam.
5. The tests in `tests/test_invoicing_restore_voided_invoice.py` are enrolled in
   `.github/workflows/atlas_invoicing_checks.yml`. `CLAUDE.md` lists the tool
   (Invoicing 20).

### Review Contract

- Acceptance criteria (the contract's implementation criteria, each with the
  test that settles it):
  1. Subject evidence restores, with every field the contract lists:
     `test_restore_with_subject_evidence`.
  2. Attachment evidence restores, and `matched_in` is `attachment`:
     `test_restore_with_attachment_evidence`.
  3. Whole-token matching, both sides:
     `test_restore_invoice_number_token_boundaries` (longer number, letter
     prefix, dash suffix, lowercase `.pdf`, bracketed subject).
  4. No Sent evidence means a refusal with the row unchanged, and with the
     specific message: `test_restore_refuses_without_sent_evidence` (not in
     Sent, no or bad timestamp, Gmail 500, not found, unsafe id).
  5. A non-void invoice is refused unchanged: `test_restore_refuses_non_void`
     (draft, sent, paid).
  6. Duplicate period, both sides:
     `test_restore_respects_recurring_period_index`.
  7. Reservation, both sides: `test_restore_respects_period_reservation`.
  8. Legacy quarantine: `test_restore_respects_legacy_period_guard`.
  9. Corrected lines total exactly as `_price_lines` computes, with tax and
     discount: `test_restore_with_corrected_line_items`. Invalid lines
     (non-finite, 101 lines, empty) are refused unchanged before any Gmail
     call: `test_restore_rejects_invalid_line_items`.
  10. Replay writes nothing, and a reused key is a conflict:
      `test_restore_idempotent_replay_and_conflict`. One CRM note on restore,
      none on replay: `test_restore_logs_one_crm_note_and_replay_logs_none`.
  11. Reachability: a restored invoice takes a payment through the
      receivables ledger and becomes `paid`:
      `test_restored_invoice_accepts_payment_allocation`.
  12. Round trip: restore, `mark_void`, restore appends a second entry:
      `test_restore_void_restore_round_trip`.
  13. No email: the Gmail mock asserts that every request is a `GET`
      (fixture teardown and handler).
  14. The read-only server is unchanged:
      `tests/test_invoicing_readonly_mcp.py` and
      `tests/test_check_invoicing_readonly_mcp_connector.py` pass.
  15. The guards are caught: in the Verification mutation run, every mutant
      but one is killed, and that survivor is explained.
- Reachability proof: `mcp.call_tool("restore_voided_invoice")` drives the
  real repository on a throwaway schema, and the payment test then records
  through the real receivables ledger.
- Affected surfaces:
  - `InvoiceRepository`: the new method, which calls the helpers that #2566
    shares;
  - `GmailTransport`;
  - `ReceivablesService` (one wrapper);
  - the write invoicing MCP;
  - `CLAUDE.md`.
- Risk areas:
  - a false receivable (criteria 3 and 4);
  - double billing (6 to 8);
  - customer email (13).
- Reviewer rules triggered: R1, R2, R3, R5, R8, R14.

### Files touched

- `.github/workflows/atlas_invoicing_checks.yml`
- `CLAUDE.md`
- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/services/receivables.py`
- `atlas_brain/storage/repositories/invoice.py`
- `atlas_brain/tools/gmail.py`
- `plans/PR-Invoicing-Restore-Voided-Invoice-Implementation.md`
- `tests/test_invoicing_restore_voided_invoice.py`

## Mechanism

**The tool**, in order:
1. Trim and check the reason and the key.
2. Admit the line items with `_admit_line_items`. An empty list is refused.
3. Resolve the invoice.
4. Read the evidence. Any lookup failure is `no_sent_evidence`.
5. Call the repository.
6. Log a CRM note unless the call was a replay.

**The repository**, in one transaction:
1. Lock the row with `SELECT ... FOR UPDATE`.
2. Replay or conflict on the idempotency key.
3. `not_void`.
4. `legacy_quarantine`, using `_is_quarantined_legacy_recurring`, the
   predicate `update_status` now shares.
5. `evidence_mismatch`, using `invoice_number_match_location`.
6. The period claim, using `_CONTACT_PERIOD_CLAIM_SQL`, the recurring writers'
   own pre-check query: `period_reserved` or `period_conflict`.
7. Price corrected lines with `_price_lines`.
8. Write the status (`sent`), `sent_at`, `sent_via`, the cleared void fields,
   the lines and totals, and the metadata with the restoration appended.
9. Apply the receivables rule, `recalculate_invoices_in_transaction`.

The recurring unique index is still checked at the `UPDATE`. Its violation maps
to `period_conflict`.

## Intentional

Clarifications of the contract, each recorded here for review:
- **Status:** the receivables rule decides it, as the contract delegates. When
  a past-due invoice has a partial payment, that rule yields `overdue`, not
  `partial`.
- **Metadata:** written read-modify-write under the row lock rather than with a
  `jsonb_set` append. Under the lock the result is the same.
- **Legacy guard:** `update_status`'s SQL guard text is unchanged
  (`test_invoice_status_update_blocks_quarantined_void_resurrection_in_repository`
  pins it). Restore uses the shared Python predicate on the locked row and
  does not copy the SQL.
- **Idempotency is per invoice.** A key found on an earlier, superseded
  restoration entry is a conflict even with the same request, because
  replaying it would report a state the invoice no longer has.
- **An empty corrected-lines list is refused** in the tool (contract criterion
  9). The shared admission accepts `[]` because `update_invoice` may legitimately
  clear a draft.
- **The Gmail message id** is also checked against `[A-Za-z0-9_-]{1,256}`
  before it goes into the request path. Gmail ids are URL-safe tokens, so this
  only closes path injection.
- **The CRM-note criterion** is settled through the dependency function with a
  recording logger. The test schema has no CRM interactions table, and
  `_log_crm` swallows failures on the MCP path, as it does for `mark_void`.
- **The reachability test** pays through `record_payment`, which is the
  receivables `create_payment` path, rather than `adjust_allocations`. Both
  reach the same ledger rule.
- **Wrapper vs private call:** `recalculate_invoices_in_transaction` is a public
  wrapper rather than a private cross-class call to `_recalculate_invoices`.

## Deferred

- Upstream root cause and prevention (record out-of-flow sends; check before
  voiding a draft): issue 2565.
- A Staff Portal control for restore.
- The data repair:
  - restoring the emailed invoices that were voided on 2026-12-06;
  - re-applying the payments that were held for them;
  - this is operational, after merge, from an operator-approved list with
    totals shown first.
- Parking predicate: hardening that does not change whether a wrong void can
  be correctly undone. Parked hardening: none.

## Verification

All of this ran against a throwaway PostgreSQL 16 cluster at
`127.0.0.1:55439`, never the live database.
- `pytest tests/test_invoicing_restore_voided_invoice.py -q`: 28 passed.
- The touched suites (`tests/test_invoice_repository.py`,
  `tests/test_invoicing_mcp_line_items.py`,
  `tests/test_monthly_invoice_generation.py`,
  `tests/test_monthly_invoice_generation_cross_pipeline_dedup.py`,
  `tests/test_receivables.py`,
  `tests/test_invoicing_approve_and_send_selection.py`,
  `tests/test_invoicing_readonly_mcp.py`,
  `tests/test_check_invoicing_readonly_mcp_connector.py`,
  `tests/test_invoicing_draft_writer_mcp.py`,
  `tests/test_commercial_billing_approvals.py`,
  `tests/test_commercial_billing_gmail_drafts.py`,
  `tests/test_invoice_payment_reminders_disabled.py` and the new file): 1109
  passed.
- **Mutation run:** each guard was removed in turn and the new test file
  re-run.
  - Killed:
    - Sent label (`not-in-sent`);
    - token boundary (three cases);
    - period claim (`test_restore_respects_period_reservation`);
    - attachment match (three);
    - replay (two);
    - not-void (three);
    - legacy quarantine;
    - timestamp (`no-timestamp`, `bad-timestamp`);
    - empty-lines refusal.
  - Survived: the unique-index mapping alone, because the period-claim
    pre-check refuses the same input first. With the pre-check removed, the
    index mapping alone kept
    `test_restore_respects_recurring_period_index` passing. With both removed,
    that test fails. So the two layers are covered together.
- `python scripts/maturity_sweep.py atlas_brain/mcp ...`: the ratchet gate
  passed, with no new brittleness above baseline.
- `bash scripts/check_ascii_python.sh`: passed.
- `ruff check --select F,E9` on the changed files: no new findings. The 17 in
  `invoicing_server.py` are already on main.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_invoicing_checks.yml` | 3 |
| `CLAUDE.md` | 15 |
| `atlas_brain/mcp/invoicing_server.py` | 156 |
| `atlas_brain/services/receivables.py` | 11 |
| `atlas_brain/storage/repositories/invoice.py` | 286 |
| `atlas_brain/tools/gmail.py` | 114 |
| `plans/PR-Invoicing-Restore-Voided-Invoice-Implementation.md` | 263 |
| `tests/test_invoicing_restore_voided_invoice.py` | 405 |
| **Total** | **1253** |
