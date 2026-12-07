# PR-MCP-Retry-Safety-Contract

## Why this slice exists

An amendment to the accepted contract
`plans/PR-MCP-Shared-Database-Lifecycle.md` (#2569). It adds behavior E4 and
criteria 17 to 19. The operator accepted the original contract on
2026-12-06; this amendment needs the operator's acceptance before Slice B2
(#2573) changes to implement it.

Codex review of #2573 found a money defect in the contract as written. E1
tells the caller `retryable: true` for every database outage. An unkeyed
`record_payment` gets a fresh key on every call by design
(`atlas_brain/storage/repositories/invoice.py`, "two identical-looking
receipts may be two real payments"). So when the invoice re-read after a
committed payment fails, "retry" records the payment twice. The same
exposure exists for `create_invoice` and `create_service`. Neither has a
key, so an outage during their write leaves the outcome unknown, and a
retry inserts a duplicate.

### Problem-derived contract

- Root cause: E1 offers a retry based only on what failed (the database),
  not on whether repeating the call can repeat an effect.
- Correct fix must touch/change:
  - the outage answer of the writes a repeat would duplicate;
  - `record_payment`'s answer once its payment has committed;
  - a declared retry class for every published invoicing tool, so the
    class stays closed.
- Must not change:
  - E1 for reads, state-setting writes, keyed writes, and outages before a
    write began;
  - tool inputs (no new idempotency key);
  - successful payloads, except the existing `invoice_status: "unknown"`
    value appearing in one more case.

## Scope (this PR)

Ownership lane: invoicing/mcp-retry-safety
Slice phase: Production hardening

Contract only, no runtime change. Slice B2 (#2573) implements it.

### Behavior (the amendment)

- **E4. Retrying is offered only when it cannot repeat an effect.**
  - E1 (`retryable: true`) applies to:
    - every read tool;
    - writes that set state, so a repeat ends in the same state
      (`update_invoice`, `mark_void`, `update_service`,
      `set_service_status`, `send_invoice`'s status step);
    - writes deduplicated by key (`restore_voided_invoice`,
      `record_payment` with `idempotency_key`, the draft writer's
      `create_draft_invoice`);
    - any write whose outage struck before its write began (for example
      during the invoice lookup or the contact resolution).
  - **Outcome unknown.** When the outage strikes at or after the write step
    of a write that a repeat would duplicate (`create_invoice`,
    `create_service`, `record_payment` without `idempotency_key`), the tool
    returns
    `{"success": false, "error_code": "database_unavailable", "retryable": false, "outcome": "unknown", "error": "The invoicing database became unavailable during this change, so it may or may not have been saved. Check before retrying."}`.
  - **Committed, then the re-read failed.** Once `record_payment` has
    recorded the payment, an outage while re-reading the invoice does not
    fail the call. It returns its existing success payload with
    `invoice_status: "unknown"`, a value that payload already uses.

### Review Contract

- Acceptance criteria (continuing the contract's numbering):
  - 17, outcome unknown: an outage during the write step of
    `create_invoice`, `create_service`, and `record_payment` without a key
    returns the outcome-unknown payload. With a key, `record_payment`
    returns E1. Settled by `test_unsafe_writes_report_outcome_unknown`.
  - 18, committed then the re-read failed: on a real throwaway schema,
    `record_payment` commits, the invoice re-read then fails with a
    connection error, and the call returns success with
    `invoice_status: "unknown"`. Exactly one payment row exists. Settled by
    `test_record_payment_refresh_outage_reports_success_once`.
  - 19, every tool declares its retry class: each published tool of the
    invoicing write, read-only and draft-writer servers appears in exactly
    one class (read, state-setting, keyed, repeat-duplicating) of a declared
    table in `atlas_brain/mcp/invoicing_server.py`. A new undeclared tool
    fails `test_every_invoicing_tool_declares_a_retry_class`, which reads
    the servers' registered tool lists.
- Reachability proof: criteria 17 and 18 call the published tools through
  FastMCP. Criterion 19 reads the registered tools, not a hand list.
- Affected surfaces (this PR): `plans/` only.
- Risk areas: a write left answering "retryable" after it may have
  committed; a read or keyed write wrongly made non-retryable.
- Reviewer rules triggered: R3, R8, R14.

### Restriction review

- `retryable: false` on the three repeat-duplicating writes after their
  write began. Need: a retry there can record a payment twice or insert a
  duplicate invoice or service. Lighter options do not meet it, since only
  a key could make the retry safe and that is a new input (not imposed).
  Kept.
- Not imposed: a new idempotency key for `create_invoice` or
  `create_service`; a retry inside the tools.

### Closure declarations

- The retry-unsafe writes (E4): CLOSED, ENUMERATED. They are the declared
  repeat-duplicating entries of the retry-class table: today
  `create_invoice`, `create_service`, and `record_payment` without a key.
  Criterion 19 makes an undeclared new tool fail, so no new write defaults
  to "retryable".

### Files touched

- `plans/PR-MCP-Retry-Safety-Contract.md`

## Mechanism

B2 implements E4:
- `_tool_failure_json` gains an outcome-unknown variant for the three
  writes, used from their write step onward.
- `record_payment` re-reads the invoice in its own guard after the commit.
- `invoicing_server.py` declares the retry-class table, and the
  criterion-19 test compares it with the registered tools of all three
  servers.

## Intentional

- An amendment document, not an edit to the merged contract file, so the
  accepted text stays as accepted and this change is reviewed on its own.
- `create_invoice` and `create_service` get no idempotency key here. That
  would change their inputs; E4 only makes their outage answer honest.

## Deferred

- The implementation: Slice B2, #2573, after acceptance.

Parked hardening: none.

## Verification

- A private-data scan of this file found nothing.
- `bash scripts/push_pr.sh` runs the managed local review.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-MCP-Retry-Safety-Contract.md` | 147 |
| **Total** | **147** |
