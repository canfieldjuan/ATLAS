# PR-Invoicing-Restore-Voided-Invoice

## Why this slice exists

Operator request (2026-12-06, "Yes, write it"): an audited way to put back an
invoice that was voided by mistake.

Today a void cannot be undone:
- The invoicing MCP voids through `mark_void`
  (`atlas_brain/mcp/invoicing_server.py:798`). It writes `status = 'void'`,
  `voided_at` and `void_reason` through `InvoiceRepository.update_status`
  (`atlas_brain/storage/repositories/invoice.py:476`), then logs a CRM note.
- `update_invoice` only edits drafts (`invoice.py:579`).
- The receivables service only applies payments to `sent`, `partial` or
  `overdue` invoices (`atlas_brain/services/receivables.py:19`).
- The only code that records a send is the commercial-billing Sent-mail
  reconciler
  (`atlas_brain/services/commercial_billing_invoice_gmail_sent_reconciliation.py:1138-1139`).
  It moves `draft` to `sent` and nothing else, and only for invoices whose
  Gmail draft Atlas created itself.

What happened on 2026-12-06:
- A batch of monthly invoices still marked `draft` in Atlas was voided as
  unsent placeholders.
- A Sent-mail check afterwards showed that most of them had been emailed to
  customers from Gmail, months earlier, with their Atlas invoice numbers. They
  did not go through the reconciler's draft flow, so Atlas never learned they
  were sent.
- Customer payments received for those months now have no invoice to apply
  to:
  - Two checks match voided invoices exactly. One of them matches only after
    a correction the operator emailed to the customer.
  - That money sits unapplied, and the open invoices for later months cannot
    be shown correctly.
- Customer names, invoice numbers and amounts are kept out of this public
  plan.

Diff budget: this PR is the contract alone, and it is over the 400-line soft
cap by itself. Its length is what makes it reviewable. Each of the ten
refusals, each of the fifteen implementation criteria with its settling test,
the row-lock execution model, the restriction review and the closure
declarations is needed to review a change to receivables state. The
implementation has its own budget, stated in Scope.

### Problem-derived contract

- Root cause, in two layers:
  1. Upstream: Atlas has no record of sends that happen outside its own
     Gmail-draft flow, so `draft` does not mean "unsent". This slice does not
     fix that layer (see Deferred).
  2. Here: a void is one-way. No owner operation returns a voided invoice to
     its real state, so a wrong void, whatever caused it, can only be fixed by
     hand-editing the database.
- The correct fix must touch or change:
  1. One repository operation that returns a `void` invoice to its post-send
     state. It runs in one transaction under the invoice row lock and appends
     an audit record of the void it undoes.
  2. Evidence. The restore is bound to a Gmail Sent message that references
     the invoice, checked through the Gmail API (Sent label, timestamp,
     subject, attachment file names). The operator's word alone is not enough:
     the failure that caused this was an unchecked assumption. The message
     time becomes `sent_at`.
  3. The duplicate protections that already exist must hold for the restored
     row:
     - the recurring unique index from migration 385
       (`idx_invoices_recurring_contact_period_source`,
       `atlas_brain/storage/migrations/385_invoices_billing_period_dedup.sql:117-118`);
     - the `invoices_billing_period_reservations` pre-check (`385...sql:133`);
     - the legacy-period guard in `update_status` (`invoice.py:517-523`).
  4. An optional corrected line set, for an invoice whose amount was corrected
     and re-sent after issue. It is admitted by the same line-item admission
     as `update_invoice` (`_admit_line_items`, `invoicing_server.py:130`).
     The old and new lines and totals go into the audit record.
  5. One tool on the write invoicing MCP server that calls the operation.
- Must not change:
  - `mark_void` or any existing status transition;
  - the Sent-mail reconciler and its draft-only transition;
  - receivables allocation rules. Payments are applied afterwards with the
    existing `adjust_allocations`, `create_payment` or `record_payment`;
  - the read-only invoicing server's tool list;
  - customer-facing email. Payment reminders stay hard-disabled
    (`atlas_brain/autonomous/tasks/invoice_payment_reminders.py:7`), and the
    restore sends nothing;
  - the monthly generator and the commercial-billing approval writer.

## Scope (this PR)

Ownership lane: eom/invoicing-mcp
Slice phase: Vertical slice

Contract only, no runtime change.
- The implementation lands as its own slice, citing this document as the
  accepted contract, and only after the operator accepts it.
- The numbered items below are that slice's scope.
- Its budget is about 420 to 480 lines including tests:
  - repository about 120;
  - Gmail about 60;
  - MCP about 60;
  - tests about 220;
  - workflow and docs about 10.
- That is slightly over the 400-line soft cap. Splitting the Gmail evidence
  method from the restore would ship a method with no caller, so the overage
  stays in one slice.

1. `GmailTransport.get_sent_message_evidence(gmail_message_id)`
   (`atlas_brain/tools/gmail.py`):
   - makes one `users.messages.get` call;
   - returns the Gmail id, thread id, internal date (UTC), Subject, To, Cc,
     RFC Message-ID and attachment file names;
   - never reads, returns, stores or logs the message body;
   - raises `GmailSentMessageLookupError` when the message is not labelled
     `SENT`, has no timestamp, or is malformed. These are the structural
     checks `_get_sent_message_metadata` already makes (`gmail.py:746-790`;
     the Sent-label check is `:782`).
2. `InvoiceRepository.restore_voided_invoice(...)`
   (`atlas_brain/storage/repositories/invoice.py`) implements the behavior
   below in one transaction.
3. MCP tool `restore_voided_invoice(invoice_id, gmail_message_id, reason,
   idempotency_key, line_items=None)`, on the write invoicing server only
   (`atlas_brain/mcp/invoicing_server.py`).
4. Tests in a new module, `tests/test_invoicing_restore_voided_invoice`, created by the implementation slice:
   - real repository and real MCP tool on a throwaway Postgres database;
   - Gmail faked only at the transport boundary (an external service, per
     `AGENTS.md` 3e.1).
5. `.github/workflows/atlas_invoicing_checks.yml` runs the new test file.
   `CLAUDE.md` lists the new tool and updates the Invoicing tool count.

### Behavior (the contract)

**Inputs:**
- an invoice UUID or invoice number;
- the Gmail message id of the Sent message that delivered the invoice;
- a non-empty reason (at most 1000 characters);
- an idempotency key (1 to 128 characters);
- optionally, `line_items`: the corrected lines.

**On success:**
- `status` is set as follows:
  - if active payments exist: `paid` or `partial`, from the existing
    amount-paid recalculation;
  - otherwise `overdue` when `due_date` is before today, by the rule
    `invoice_overdue_check` applies
    (`atlas_brain/autonomous/tasks/invoice_overdue_check.py:39-42`);
  - otherwise `sent`.
- `sent_at` is the evidence message's internal date, and `sent_via` is
  `gmail`.
- `voided_at` and `void_reason` are cleared.
- `paid_at` is set only if the recalculation sets it.
- One entry is appended to `metadata.restorations`, with:
  - `restored_at`, `reason` and `idempotency_key`;
  - `request_fingerprint`: a hash of invoice id, message id, reason and
    line items;
  - `evidence`:
    - Gmail id, thread id and RFC Message-ID;
    - `sent_at`, Subject, To and Cc;
    - `matched_in`: `subject` or `attachment`;
    - `recipient_matches_customer`: true or false;
  - `previous`: `status`, `voided_at`, `void_reason`, `sent_at` and
    `sent_via` as they were;
  - when lines change, also `old_line_items`, `old_total`, `new_line_items`
    and `new_total`.
- When `line_items` is given:
  - subtotal, tax, total and `amount_due` are recomputed by the same
    calculation `update_invoice` uses (`_line_items_with_amounts`,
    `invoice.py:96`);
  - `needs_hours` is cleared only by the existing `_line_items_are_billable`
    rule (`invoice.py:62`).
- A CRM interaction is logged, as `mark_void` does.
- The tool returns JSON with `success`, `invoice_number`, `status`,
  `sent_at`, `total_amount`, `amount_due`, `matched_in` and
  `recipient_matches_customer`.

**Replay:** a repeat call with the same idempotency key and the same request
fingerprint, against an invoice whose latest restoration entry carries that
key, returns the original success result without writing anything. The same
key with a different fingerprint is refused as an idempotency conflict.

**Refusals.** Each returns `success: false` with its own error, and nothing is
written:
- R-1: the invoice is not found.
- R-2: the invoice is not `void` (and the call is not a replay).
- R-3: the reason is empty or too long, or the idempotency key is missing or
  too long.
- R-4: the Gmail lookup fails for any reason, including transport, permission
  and parse errors, or the message is not in Sent. This fails closed.
- R-5: the message does not reference the invoice. The invoice number must
  appear as a whole token, case-insensitive, in the Subject or in an
  attachment file name. Whole token means the characters next to it are not
  letters, digits or `-`. So `INV-2026-0001` does not match `INV-2026-00012`
  or `XINV-2026-0001`, but does match `INV-2026-0001.pdf`.
- R-6: restoring would create a second live recurring invoice for the same
  customer and billing period. The unique-index violation is mapped to this
  error and the transaction rolls back.
- R-7: a billing-period reservation exists for the invoice's `contact_id` and
  `billing_period`.
- R-8: the legacy-period guard in `update_status` applies: a void
  `monthly_auto` or `eom_commercial_billing` row with no billing period and the
  legacy flag. The existing quarantine stays in force.
- R-9: `line_items` is rejected by `_admit_line_items`. The messages are the
  same as `update_invoice`'s.
- R-10: an idempotency conflict (same key, different fingerprint).

**Execution model** (`AGENTS.md` 3k.4; the component is PostgreSQL row locks
plus the existing unique index; nothing is hand-rolled):
- The Gmail evidence is fetched and checked before the database transaction.
  Network I/O never happens while the row lock is held.
- One transaction then:
  1. locks the invoice row with `SELECT ... FOR UPDATE`;
  2. re-checks `status = 'void'`, or handles a replay;
  3. checks the reservation;
  4. writes the status, timestamps, lines and audit entry;
  5. recalculates the amount paid.
  Postgres checks the unique index at the `UPDATE`.
- Interleavings this admits:
  - Two restores of the same invoice: the second waits on the row lock, then
    sees a non-void row. It gets a replay result if the key and fingerprint
    match, otherwise R-2.
  - A concurrent `mark_void`: serialized by the same row lock.
  - A recurring writer creating the same customer and period: whichever
    commits second hits the unique index. That is database-enforced, whichever
    writer it is.
  - A concurrent payment allocation: it cannot target a void invoice, because
    the receivables service requires an open status under its own `FOR UPDATE`
    lock (`receivables.py`, `_lock_and_validate_invoices`).
- Invariant across every admitted interleaving: at most one live recurring
  invoice per customer and billing period, and exactly one restoration entry
  per successful, non-replay restore.
- Explicit assumption: reservation rows are written only by migration 385's
  backfill, so the in-transaction reservation check does not race a
  concurrent insert.

### Review Contract

This PR is reviewed as a contract. Each criterion asks whether the contract is
decidable and complete enough to review the implementation against it.
- Every success field and every refusal (R-1 to R-10) states what is written
  and what is not. Settled by "Behavior (the contract)" above.
- Every implementation acceptance criterion below names the test that settles
  it. Settled by the list below: each item names a test or an existing test
  file.
- The execution model names the component (PostgreSQL row locks plus the
  migration 385 unique index), the interleavings it admits, the invariant over
  them, and the one explicit assumption, as `AGENTS.md` 3k.4 asks. Settled by
  "Execution model".
- Each restriction has a stated need or is explicitly not imposed. Settled by
  "Restriction review".
- Each enumerated set answers the three closure questions. Settled by
  "Closure declarations".
- No customer names, invoice numbers, amounts or addresses appear in this
  public file. Settled by the private-data scan recorded in Verification.
- Affected surfaces (this PR): `plans/` only.
- Risk areas: a contract that lets the implementation create a false
  receivable, double-bill, or email a customer.
- Reviewer rules triggered: R14. The implementation PR will trigger R1, R2,
  R3, R5 and R8, listed below.

### Implementation acceptance criteria

The implementation PR is reviewed against these.

- Acceptance criteria:
  1. A voided monthly invoice with Sent evidence matched in its Subject is
     restored with all of the following: status `sent` or `overdue` by due
     date, `sent_at` equal to the message time, `sent_via = 'gmail'`, null
     `voided_at` and `void_reason`, one restoration entry carrying the
     previous void fields and the evidence, and one CRM note. Settled by
     `test_restore_with_subject_evidence` (database-backed, through
     `mcp.call_tool`).
  2. A match only in an attachment file name restores, and `matched_in` is
     `attachment`. Settled by `test_restore_with_attachment_evidence`.
  3. Whole-token matching on both sides:
     - a message naming only a longer number with the same prefix is refused;
     - a message naming only a number with a letter prefix is refused;
     - a `.pdf` file name containing the exact number is accepted.
     Settled by `test_restore_invoice_number_token_boundaries`.
  4. A message outside Sent, a message with no timestamp, and a transport
     error each refuse, and the invoice row is equal field by field before and
     after. Settled by `test_restore_refuses_without_sent_evidence`.
  5. Draft, sent and paid invoices are refused unchanged. Settled by
     `test_restore_refuses_non_void`.
  6. Duplicate protection, both sides:
     - with another live recurring invoice for the same customer and period,
       the restore is refused and the invoice stays void;
     - with that other invoice void, the restore succeeds.
     Settled by `test_restore_respects_recurring_period_index`.
  7. A matching reservation refuses the restore; no reservation lets it
     proceed. Settled by `test_restore_respects_period_reservation`.
  8. A legacy-quarantined void row is refused unchanged. Settled by
     `test_restore_respects_legacy_period_guard`.
  9. Corrected lines:
     - the total is recomputed exactly as `update_invoice` would compute it;
     - the audit entry carries the old and new lines and totals;
     - a non-finite price, more than the maximum line count, and an empty list
       are each refused unchanged.
     Settled by `test_restore_with_corrected_line_items` and
     `test_restore_rejects_invalid_line_items`.
  10. Replay: the same key with the same request returns the first result and
      writes nothing (one restoration entry, unchanged `updated_at`). The same
      key with a different request is refused. Settled by
      `test_restore_idempotent_replay_and_conflict`.
  11. Reachability: after a restore, the receivables service allocates a
      payment to the invoice and its status becomes `paid`. Settled by
      `test_restored_invoice_accepts_payment_allocation`.
  12. Reversible: `mark_void` on a restored invoice works, and a second
      restore appends a second entry. Settled by
      `test_restore_void_restore_round_trip`.
  13. No email: the fake transport records no `send` or `create_draft` call
      during any restore test. Settled by an assertion in each
      database-backed test.
  14. The read-only server is unchanged. Settled by the existing
      `tests/test_invoicing_readonly_mcp.py` and
      `tests/test_check_invoicing_readonly_mcp_connector.py`
      (`EXPECTED_READONLY_TOOLS`).
  15. The tests catch the guards: removing the Sent-label check, the
      token-boundary check or the reservation check each makes at least one
      named test fail. Settled by a local mutation run recorded in
      Verification.
- Reachability proof: `restore_voided_invoice` on the write MCP server, called
  through `mcp.call_tool`, calls `InvoiceRepository.restore_voided_invoice`,
  and the result is a persisted invoice row. The same test then reaches the
  receivables allocation path (criterion 11).
- Affected surfaces: `InvoiceRepository` (a new method), `GmailTransport` (a
  new read-only method), the write invoicing MCP (one new tool) and
  `CLAUDE.md`.
- Risk areas:
  - money: restoring an invoice the customer never received creates a false
    receivable (criteria 3 and 4);
  - double billing (criteria 6 to 8);
  - customer-visible email (criterion 13);
  - privacy: Subject and recipients are stored in invoice metadata. They are
    already on the invoice or the customer record; the body is never read.
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/mcp/**`), R8
  (invoicing: idempotency and audit; row-lock execution model), R14.

### Restriction review

Each restriction, the need it serves, and the decision:
- Only void invoices can be restored. That is the operation's meaning; kept.
- Sent-mail evidence is required. Without it, an invoice that was never sent
  could become a receivable the customer never received. The lighter rule,
  operator assertion, is exactly what failed on 2026-12-06. Kept.
- The evidence must name the invoice number. It binds the message to the
  invoice; kept.
- Duplicate-period refusal (R-6), reservation refusal (R-7) and the legacy
  quarantine (R-8). These are existing guarantees against double billing;
  kept.
- A non-empty reason and an idempotency key. They serve the audit trail and
  safe retries of a money-state change (R8); kept.
- Not imposed: the recipient matching the customer's email on file. No need
  is shown: customers change their accounts-payable addresses. It is reported
  as `recipient_matches_customer`, not refused.
- Not imposed: the message being newer than the invoice's `created_at`. The
  number match already binds the message, and imported rows can have a later
  `created_at` than their real send.

### Closure declarations

- Evidence match surfaces {Subject, attachment file names}:
  1. OPEN: an invoice number could also appear in the body, a forwarded
     header, or an inline image.
  2. ENUMERATED, authored here.
  3. A number that appears only outside these surfaces is refused (R-5). This
     is the safe side: it never creates a receivable, and the operator can
     choose another Sent message.
- Duplicate protections {recurring unique index, period reservations, legacy
  quarantine}:
  1. CLOSED for the current dedup owners: migration 385 plus `update_status`.
  2. ENUMERATED from `385_invoices_billing_period_dedup.sql` and
     `invoice.py:517-523`.
  3. A future dedup mechanism added elsewhere is not consulted. The unique
     index is database-enforced for every writer, so any new recurring source
     joins it only by changing that index, which a review would catch.
- Post-restore statuses {sent, overdue, partial, paid}:
  1. CLOSED: the invoice status vocabulary minus `draft` and `void`.
  2. DERIVED at restore time from the existing amount-paid recalculation and
     the overdue rule.
  3. There is no outside: the computation can only yield these.

### Boundary-change enumeration

- New boundary: void to non-void. There was none before.
- Fields written: `status`, `sent_at`, `sent_via`, `voided_at`, `void_reason`,
  `paid_at` (only through the recalculation), `metadata.restorations`, and
  optionally the line items and totals.
- Caller and input shapes: one caller, the MCP tool. `invoice_id` is a UUID or
  an invoice number. `gmail_message_id` is validated by
  `_gmail_message_identifier` (`gmail.py:218`). `line_items` is absent, an
  array, or JSON text, as `_admit_line_items` admits.

### Deployed-config probing

The live Gmail token already allows reading Sent messages: on 2026-12-06 the
running transport fetched Sent messages with `messages.get` while checking
these invoices. No new scope or config key is needed.

The implementation slice will touch:
- `atlas_brain/storage/repositories/invoice.py`
- `atlas_brain/tools/gmail.py`
- `atlas_brain/mcp/invoicing_server.py`
- a new test module, `tests/test_invoicing_restore_voided_invoice`
- `.github/workflows/atlas_invoicing_checks.yml`
- `CLAUDE.md`

### Files touched

- `plans/PR-Invoicing-Restore-Voided-Invoice.md`

## Mechanism

The MCP tool works in this order:
1. Admit the line items, if any, with `_admit_line_items`.
2. Resolve the invoice.
3. Fetch the evidence with `get_sent_message_evidence`.
4. Match the invoice number against the Subject and attachment names with one
   whole-token rule: `re.escape(number)` with `(?<![A-Za-z0-9-])` and
   `(?![A-Za-z0-9-])` boundaries, case-insensitive. The token class is closed
   and bounded (`AGENTS.md` mechanism tier 4); the Sent label and timestamp
   come from Gmail's structured fields.
5. Call the repository.

The repository method runs the single transaction described in the execution
model:
- It computes the status from the recalculated payments and the due date.
- It builds the restoration entry and appends it with `jsonb_set` on
  `metadata`.
- It maps the `UniqueViolationError` of
  `idx_invoices_recurring_contact_period_source` to R-6.
- It returns the updated row.

The legacy guard is enforced by the same predicate `update_status` uses. The
new method shares that predicate rather than copying it.

## Intentional

- The audit goes in `metadata.restorations`, appended by code. Invoices have
  no event table, and this matches how other invoice audit facts are stored.
  A new table would add schema for one operation.
- The status is computed at restore time rather than left for the daily
  overdue task, so the row is never briefly `sent` when it is past due.
- One evidence message per call. For a corrected invoice, the operator picks
  the message that carried the correction or the original send, and the
  reason records the context.
- The tool is MCP only. A Staff Portal control would change operator-facing
  product shape, so it is deferred.

## Deferred

- Upstream root cause: record Gmail sends of invoices made outside Atlas's
  own draft flow, so `draft` means unsent. A new GitHub issue will be filed
  when the implementation PR opens.
- Prevention: `mark_void` on a draft could first look for Sent mail naming the
  invoice and refuse or warn. Same issue.
- A Staff Portal control for restore.
- The data repair itself: restoring the specific invoices and re-applying the
  payments. That is operational, done after merge from an operator-approved
  list with totals shown first, outside this PR.
- Parking predicate: hardening that does not change whether a wrong void can
  be correctly undone (for example, batch restore or UI). Parked hardening:
  none.

## Verification

This contract PR:
- A private-data scan of this file for customer names, check and invoice
  numbers, dollar amounts and email addresses found none.
- `bash scripts/push_pr.sh` runs the managed local review (plan shape, body,
  guard-class closure and rule-trigger audits) before the push.

The implementation PR will record:
- `pytest` on the new restore test module against the
  throwaway Postgres at `127.0.0.1:55439`, never the live database;
- the existing invoicing suites in `.github/workflows/atlas_invoicing_checks.yml`;
- the mutation run for criterion 15.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Invoicing-Restore-Voided-Invoice.md` | 480 |
| **Total** | **480** |
