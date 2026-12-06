# PR-Invoicing-Share-Invoice-Rule-Helpers

## Why this slice exists

This is the first of two stacked PRs that implement the accepted contract
`plans/PR-Invoicing-Restore-Voided-Invoice.md` (PR 2564).

That contract requires the restore operation to reuse three rules that today
live inline in `InvoiceRepository` methods, rather than copy them:
- how an invoice's lines are priced (`update_invoice`);
- whether a customer and billing period are already claimed (the recurring
  writers' pre-check in `get_by_contact_and_period`);
- the quarantined-legacy-invoice guard (`update_status`).

This PR moves each rule into one module-level helper and points the existing
method at it, with no behavior change. The restore feature lands in the
stacked PR that follows, so each PR stays within the operator's PR-size rule
and the refactor can be reviewed on its own.

### Problem-derived contract

- Root cause: each rule exists only as code inside one method, so a second
  caller could only copy it, and copies drift.
- Correct fix must touch: `atlas_brain/storage/repositories/invoice.py` only.
  - Extract `_price_lines` from `update_invoice`.
  - Extract `_CONTACT_PERIOD_CLAIM_SQL` from `get_by_contact_and_period`.
  - Extract `_LEGACY_PERIOD_GUARD_READY_SQL` and
    `_is_quarantined_legacy_recurring` from `update_status`.
  - Each method then calls the helper.
- Must not change:
  - any query text's meaning;
  - pricing arithmetic;
  - `update_status`'s SQL mutation guard, which stays inline (pinned by
    `test_invoice_status_update_blocks_quarantined_void_resurrection_in_repository`);
  - any public signature.

## Scope (this PR)

Ownership lane: eom/invoicing-mcp
Slice phase: Vertical slice

1. `_price_lines(current, line_items, *, tax_rate, discount_amount)` returns a
   `_PricedLines` carrying the lines, tax, discount, subtotal, total and the
   `needs_hours`-adjusted metadata, computed exactly as `update_invoice` did.
2. `_CONTACT_PERIOD_CLAIM_SQL` is the unchanged `get_by_contact_and_period`
   query, now a module constant.
3. `_LEGACY_PERIOD_GUARD_READY_SQL` is the unchanged column-readiness query.
   `_is_quarantined_legacy_recurring(row)` is the unchanged Python half of the
   `update_status` post-check.

### Review Contract

- Acceptance criteria:
  1. `update_invoice` behaves identically. Settled by
     `tests/test_invoicing_mcp_line_items.py` and
     `tests/test_monthly_invoice_generation.py` (needs_hours clearing,
     totals).
  2. The recurring pre-check behaves identically. Settled by
     `tests/test_invoice_repository.py`
     (`test_real_postgres_billing_period_dedup_scoping_and_void_exclusion`
     and `test_real_postgres_billing_period_backfill_and_collision_handling`)
     and `tests/test_monthly_invoice_generation_cross_pipeline_dedup.py`.
  3. The quarantined-void guard behaves identically and its SQL text is
     unchanged. Settled by `tests/test_invoice_repository.py`, including the
     source-text pin.
  4. The diff contains no new behavior. Settled by the cold diff
     reconstruction in the PR body: every changed line is a move plus a call
     site.
- Reachability proof: unchanged call sites. The suites above drive
  `update_invoice`, `get_by_contact_and_period` and `update_status` through
  their real callers on a throwaway schema.
- Affected surfaces: `InvoiceRepository.update_invoice`,
  `get_by_contact_and_period` and `update_status`.
- Risk areas: a silent change to pricing or to the duplicate-period pre-check.
- Reviewer rules triggered: R1, R3, R8, R14.

### Files touched

- `atlas_brain/storage/repositories/invoice.py`
- `plans/PR-Invoicing-Share-Invoice-Rule-Helpers.md`

## Mechanism

Each block moves verbatim into a module-level helper or constant, and the
method now calls it. `_PricedLines` is a frozen dataclass so `update_invoice`
reads the same seven values it computed before.

## Intentional

- `update_status`'s SQL guard stays inline. Only its Python post-check uses the
  helper, because the source-text pin asserts the SQL lives in that method.
- No new tests: this slice adds no behavior, and the existing suites are the
  equivalence proof.

## Deferred

- The restore operation, Gmail Sent evidence and MCP tool: the stacked PR.
- Upstream cause: issue 2565.
- Parking predicate: anything beyond moving these three rules. Parked
  hardening: none.

## Verification

All on a throwaway PostgreSQL 16 cluster at `127.0.0.1:55439`, never the live
database.
- These suites passed: `tests/test_invoice_repository.py`,
  `tests/test_invoicing_mcp_line_items.py`,
  `tests/test_monthly_invoice_generation.py`,
  `tests/test_monthly_invoice_generation_cross_pipeline_dedup.py`,
  `tests/test_receivables.py`,
  `tests/test_invoicing_approve_and_send_selection.py`,
  `tests/test_invoicing_draft_writer_mcp.py`,
  `tests/test_commercial_billing_approvals.py`,
  `tests/test_commercial_billing_gmail_drafts.py` and
  `tests/test_legacy_monthly_autoinvoice_writer_harness.py`.
  The result was 1065 passed, 2 skipped.
- `ruff check --select F,E9 atlas_brain/storage/repositories/invoice.py`:
  clean.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/storage/repositories/invoice.py` | 213 |
| `plans/PR-Invoicing-Share-Invoice-Rule-Helpers.md` | 126 |
| **Total** | **339** |
