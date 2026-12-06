# PR-Invoicing-Needs-Hours-Credit-Lines

## Why this slice exists

Operator request (2026-12-06, "Yes fix it"). On the live invoicing MCP, the
FireFly Grill November draft `INV-2026-Nov-0564` was updated with real hours:
17 dated "Daily Cleaning" lines (58.01 hours at $27) plus one credit line
(quantity 1, unit price -175.23) that the operator agreed with the customer. The
update stored every line, and the total came to $1,391.04. But
`metadata.needs_hours` stayed `true`. `list_pending_drafts` still reports the
`needs_hours` blocker, and `approve_and_send` would refuse to mail the invoice.
An hourly invoice that carries a credit can never become sendable through
Atlas.

Diff budget: the total is slightly over the 400-line soft cap because of this
plan, which was accepted as a contract before code. The code change is about
30 lines in one function; the rest is its two-sided tests.

### Problem-derived contract

- Root cause: `needs_hours` is set by the monthly generator on Per Hour drafts.
  Their placeholder lines carry `quantity = _PER_HOUR_PLACEHOLDER_QTY` (0)
  (`atlas_brain/autonomous/tasks/monthly_invoice_generation.py:34-35`,
  `:698-699`). The only place that clears the flag is
  `InvoiceRepository.update_invoice`. It clears the flag when the replacement
  lines pass `_line_items_are_billable`
  (`atlas_brain/storage/repositories/invoice.py:594-600`). That predicate
  (`:62-73`) does not test the condition the flag stands for ("the hour
  placeholders have been filled in"). It tests "every line has a positive
  quantity AND a positive unit price". That differs from "hours entered" in
  three ways:
  1. A credit or discount line (negative unit price) or a no-charge line (unit
     price 0) keeps the flag set, even when every hour line is filled. The
     plan that introduced the predicate (`60b3dd771`,
     `plans/PR-Invoicing-Approval-Blockers-Import-Cycles.md`) states no need
     for the positive-price requirement. The accepted line-items contract
     (PR 2557) keeps credit lines allowed.
  2. A credit written as a negative quantity (for example -1 x 175.23) keeps
     the flag set, but it is not a placeholder. Placeholders are exactly
     quantity 0.
  3. A line stored without a `quantity` key is billed as quantity 1
     (`_line_items_with_amounts`, `invoice.py:83`), but the predicate reads it
     as quantity 0 (`:68`). It therefore blocks a line that bills. The MCP
     stores lines without that key when the caller omits quantity
     (`invoicing_server.py:153`, `exclude_unset=True`).
- Correct fix must touch/change:
  1. The predicate, and only the predicate. It must answer "hours entered":
     - the list is non-empty;
     - no line has an effective quantity of 0, so no placeholder is left;
     - at least one line has an effective quantity > 0 and a unit price > 0,
       so some work is billed;
     - "effective" quantity and unit price use the same defaults the amount
       calculation uses (quantity 1, unit price 0);
     - a value that does not parse as a finite number fails closed (the flag
       stays).
  2. Tests on both sides of the predicate. Also one test through the real
     `update_invoice` MCP tool against the real repository on a throwaway
     schema, proving that a FireFly-shaped update clears the blocker and that
     an update that leaves a placeholder does not.
- Must not change:
  - the generator (where and when the flag is set);
  - the two readers of the flag (`_annotate_draft` blocker,
    `invoicing_server.py:1170`, and the `approve_and_send` gate, `:1375-1387`);
  - the `subtotal_zero` warning;
  - amount and subtotal calculation;
  - MCP line-item admission (PR 2557);
  - draft-only editing;
  - the rule that an update without `line_items` leaves the flag alone;
  - the rule that `update_invoice` only ever clears the flag, never sets it;
  - every other metadata key.

## Scope (this PR)

Ownership lane: eom/invoicing-mcp
Slice phase: Functional validation

1. `_line_items_are_billable` (`atlas_brain/storage/repositories/invoice.py`)
   implements the "hours entered" rule above. The name and its single call
   site stay; the docstring states the rule.
2. Predicate tests in `tests/test_monthly_invoice_generation.py` cover both
   error directions and the boundaries. The existing
   `test_line_items_are_billable_requires_all_positive_quantities` keeps
   passing unchanged: its four cases hold under the new rule.
3. A database-backed test in `tests/test_invoicing_mcp_line_items.py` runs the
   real tools on a throwaway schema:
   - generator-shaped placeholder draft with `needs_hours: true`;
   - `update_invoice` with filled hour lines plus a credit line;
   - the flag clears, `list_pending_drafts` reports no blocker, and
     `approve_and_send(dry_run=True)` lists it as sendable;
   - a second draft updated with one placeholder still at quantity 0 stays
     blocked, and the dry run skips it with the needs-hours reason.
4. `.github/workflows/atlas_invoicing_checks.yml` adds the new predicate
   test's name to its `-k` selection.

### Review Contract

- Acceptance criteria:
  1. Credit and no-charge lines no longer keep the flag. A list of filled
     hour lines plus a negative-unit-price line, a negative-quantity line, or
     a zero-price line clears it. Settled by the predicate test cases and by
     the database-backed MCP test.
  2. A remaining placeholder still blocks. Any line with an effective
     quantity of 0 keeps the flag, including `0`, `0.00`, `"0"` and `-0.0`,
     alongside filled lines. Settled by predicate test cases.
  3. No billed work, no clear. Settled by predicate test cases for:
     - an empty list;
     - only credit lines;
     - only zero-price lines;
     - only negative-quantity lines.
  4. Defaults match billing. A line without a `quantity` key and with a
     positive price counts as quantity 1 and clears the flag; a line without
     `unit_price` counts as price 0. Settled by predicate test cases.
  5. Fail closed on bad numbers. `"abc"`, `None`, `NaN`, `Infinity` and
     `-Infinity` in quantity or unit price keep the flag. Settled by predicate
     test cases.
  6. The readers are unchanged. On the real tools, a cleared draft has no
     blocker in `list_pending_drafts`, and a still-flagged draft is skipped by
     `approve_and_send(dry_run=True)` with the existing reason. Settled by the
     database-backed test.
  7. The new tests fail against the old predicate. Settled by a local
     mutation run (old predicate restored) recorded in Verification.
- Reachability proof:
  - the MCP `update_invoice` tool calls `InvoiceRepository.update_invoice`,
    which calls `_line_items_are_billable`; the result is persisted
    `metadata.needs_hours`;
  - that metadata is read by `list_pending_drafts` and `approve_and_send`;
  - the database-backed test drives exactly this path through `mcp.call_tool`.
- Affected surfaces: `InvoiceRepository.update_invoice` (every caller: the
  invoicing MCP and the draft-writer server's `update_draft_invoice`, which
  delegates to it). Readers of `metadata.needs_hours` are unchanged.
- Risk areas:
  - money: a still-unfilled hourly draft must not become sendable (criteria
    2, 3, 5);
  - customer-visible output: a now-sendable draft whose credits reach or
    exceed its hours has a total of $0 or below (see Deferred).
- Reviewer rules triggered: R1, R2, R9 (guard: both error directions and
  boundaries), R13 (fix the predicate's meaning, not the FireFly instance),
  R14.

### Boundary-change enumeration

- Boundary path/seam: the `needs_hours` clearing decision in
  `InvoiceRepository.update_invoice` (`invoice.py:594-600`, via
  `_line_items_are_billable`). This is the only path that turns the blocker
  off.
- Replaced-path behaviors:
  - old rule: clear only if every line has quantity > 0 and unit price > 0
    (missing quantity read as 0);
  - new rule: clear if non-empty, no effective quantity is 0, and at least
    one line has effective quantity > 0 and unit price > 0 (missing quantity
    read as 1, missing price as 0), with unparseable or non-finite values
    failing closed.
- Guard-relevant fields: `quantity` and `unit_price` of each replacement line.
- Caller x input shape:
  - callers: the invoicing MCP `update_invoice` (arrays and JSON text, admitted
    by PR 2557) and the draft-writer `update_draft_invoice` (delegates);
  - shapes, one test case each: placeholder lines, filled lines, credit
    lines, no-charge lines, negative-quantity lines, keyless lines,
    malformed numbers.

### Deployed-config probing

N/A - no config or environment value is read by this rule.

### Files touched

- `.github/workflows/atlas_invoicing_checks.yml`
- `atlas_brain/storage/repositories/invoice.py`
- `plans/PR-Invoicing-Needs-Hours-Credit-Lines.md`
- `tests/test_invoicing_mcp_line_items.py`
- `tests/test_monthly_invoice_generation.py`

## Mechanism

`_line_items_are_billable(items)` reads each line's effective quantity
(`quantity`, default 1) and effective unit price (`unit_price`, default 0) as
`Decimal`. These are the defaults `_line_items_with_amounts` bills with. It
returns `False` for any of these:
- an empty list;
- any value that does not parse;
- any non-finite value;
- any line whose effective quantity is 0.

Otherwise it returns `True` only if at least one line has an effective quantity
> 0 and an effective unit price > 0. Negative quantities and negative or zero
prices are allowed on the other lines. `update_invoice` keeps calling the
predicate exactly as today: only when replacement `line_items` are supplied and
the flag is set.

## Intentional

- "Placeholder" means effective quantity 0, the value the generator writes. A
  line the operator deliberately enters as 0 hours is treated the same way and
  blocks. The operator removes no-work days instead, as was done on
  `INV-2026-Nov-0564`. This keeps the blocker fail-closed without a new
  marker.
- The `(hours TBD - update before sending)` description suffix is not part of
  the rule. Today a filled line that keeps that text clears the flag. This
  slice does not change that (see Deferred).
- Restriction review (each restriction this change keeps, narrows or drops):
  - "No line at effective quantity 0": kept. It is the placeholder the flag
    exists for.
  - "At least one line with positive quantity and price": kept. An update
    that bills no work has not entered hours.
  - "Every line has a positive unit price": dropped. No stated need, and it
    excludes credit and no-charge lines that the line-items contract allows.
  - "Every line has a positive quantity": narrowed to non-zero. A negative
    quantity is a credit, not a placeholder.
  - "Missing quantity counts as 0": corrected to 1, to match billing.
- Rejected: deriving the blocker from line items at read time instead of the
  stored flag. That changes two readers and the generator contract for no
  extra protection. The stored flag stays the single owner.
- Rejected: special-casing a "credit" description or a `kind` key. That is a
  proxy for the real condition and misses unlabeled credits.

## Deferred

- Mailing a draft whose total is $0 or negative.
  - `approve_and_send` has no total check for any draft. `subtotal_zero` is
    only a warning, and a negative total is not flagged at all. This is
    already true for non-hourly drafts.
  - After this slice, an hourly draft whose credits equal or exceed its hours
    can reach the same path.
  - Whether such an invoice may be mailed is a product decision. It is filed
    as ATLAS issue 2561, together with the leftover-placeholder-text gap above.
- Existing flagged drafts are not recomputed. `INV-2026-Nov-0564` clears when
  its lines are re-saved through `update_invoice` after this ships and the
  live MCP is redeployed.

Parked hardening: none.

## Verification

Run locally on 2026-12-06 (Ubuntu 24.04, repo venv). Database tests used a
throwaway PostgreSQL 16 cluster on 127.0.0.1:55439, never the live database.

- `pytest tests/test_monthly_invoice_generation.py -k "<the three workflow
  names>"` -> 29 passed: the 27 new predicate cases plus the two existing
  tests, unchanged.
- `pytest tests/test_invoicing_mcp_line_items.py` with no database -> 264
  passed, 290 skipped. With `ATLAS_RECEIVABLES_TEST_DATABASE_URL` on the
  throwaway cluster -> 554 passed.
- The database-backed test reads stored metadata through
  `InvoiceRepository.get_by_id`, like the file's `_stored_lines`. The
  `get_invoice` tool also reads `customer_payments`, which the throwaway
  schema does not create.
- Mutation, old predicate restored through a pytest plugin, same selection
  -> 7 failed. The failures:
  - the four credit and no-charge cases;
  - the line without a quantity key;
  - `quantity: "Infinity"`, which the old rule let through;
  - the database-backed test.
- Mutation, one clause of the new predicate removed at a time (failures out
  of the same 30 tests):
  - empty-list check -> 2;
  - parse errors pass -> 5;
  - finite check -> 3;
  - zero-quantity check -> 6;
  - "bills work" check -> 6;
  - missing quantity read as 0 -> 1.
- `python scripts/check_guard_class_closure.py --base origin/main --strict`
  -> "OK: no guard-shaped change without a property test."
- `bash scripts/check_ascii_python.sh` -> exit 0.
- After merge and redeploy: re-save `INV-2026-Nov-0564`'s current lines and
  confirm `list_pending_drafts` shows no `needs_hours` blocker for it.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_invoicing_checks.yml` | 2 |
| `atlas_brain/storage/repositories/invoice.py` | 38 |
| `plans/PR-Invoicing-Needs-Hours-Credit-Lines.md` | 276 |
| `tests/test_invoicing_mcp_line_items.py` | 66 |
| `tests/test_monthly_invoice_generation.py` | 57 |
| **Total** | **439** |
