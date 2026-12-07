# PR-Invoicing-MCP-Derived-Facts

## Why this slice exists

Slice 1 of the accepted contract
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575, accepted by the
operator on 2026-12-07) is the read model. It lands as three PRs so each
stays reviewable:
- **this one** puts the derived invoice facts (V2 to V5) in one SQL owner
  and has `get_invoice` report them;
- **part 2** pages `list_invoices` and `search_invoices` on that owner
  (L1 to L5);
- **part 3** moves `list_pending_drafts` onto it.

### Problem-derived contract

- Root cause (contract root causes 3 and 4):
  - No field says what an invoice owes, how late it is, or whether it is a
    test fixture.
  - The receivables recalculation sets `overdue` before `partial`, so a
    partly paid invoice past due reads `overdue`.
  - `amount_due` on a voided invoice is still its total, so a model that
    sums it overstates what is owed.
- The correct fix must touch:
  - one SQL expression set in the invoice repository that derives
    `payment_state`, `amount_owed`, `days_past_due` and `is_test` from a row
    and an `as_of` date;
  - every reader takes those facts from that owner, and no MCP module
    computes them itself.
- Must not change: the stored data, the existing fields of `get_invoice`,
  the write tools, and what `approve_and_send` mails.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 5

1. `atlas_brain/storage/repositories/invoice.py`:
   - `_derived_facts_sql()`, V2 to V5 as three lateral joins on
     `invoices i`, with `$1` always `as_of`;
   - `TEST_INVOICE_SOURCE`, `InvoiceRecord`, and
     `get_invoice_record(invoice_id | invoice_number, as_of)`;
   - `_row_to_dict` converts `amount_owed` like the other money columns.
2. `atlas_brain/mcp/invoicing_server.py`: `get_invoice` reads
   `get_invoice_record`. It returns a top-level `as_of` and the four facts
   inside the record. Its description names it as the tool for line items
   and payments.
3. `tests/test_invoicing_mcp_read_model.py` (new).
4. `.github/workflows/atlas_invoicing_checks.yml`: the new test file joins
   both triggers and the PostgreSQL-backed MCP step.

### Review Contract

- Acceptance criteria (contract numbering):
  - **1, derivation oracle.**
    - 315 invoices are seeded over the product of:
      - status: the six plus an unknown `disputed`;
      - `amount_paid`: zero, part, all, over, and negative;
      - due date: past, today, and future;
      - `source`: `test`, `manual`, and null.
    - Each invoice is read back through `get_invoice_record`. Its four facts
      equal an independent Python oracle, and the V3 invariant holds.
    - Settled by `test_invoice_derived_facts_match_oracle`.
  - **4, the `get_invoice` half.**
    - Through the published tool on the write and read-only servers, by
      invoice number in either case and by UUID:
      - the record keeps its 31 line items and its payments;
      - it adds the facts (`partial`, `amount_owed` 60.0, 3 days past due,
        not a test) and the top-level `as_of`.
    - A test invoice reports `is_test: true`. Not-found is unchanged.
    - Settled by `test_get_invoice_keeps_full_record_and_reports_facts`.
  - **Closure (derived facts, declaration 2).**
    - The AST scan covers every module in `atlas_brain/mcp` that imports the
      invoice repository or the invoicing server. In those modules:
      - no comparison or arithmetic reads `amount_due`, `amount_paid`,
        `due_date` or `source` (f-string formatting is not computing);
      - every dict entry keyed by a derived fact takes its value by a
        same-key subscript.
    - Eight positive controls prove that the scan flags violations, and two
      negative controls prove that it passes allowed code.
    - Settled by `test_derived_facts_single_owner`.
  - **Mutation runs.** Each of 11 mutants is applied, run and restored, and
    each fails its test:
    - V2's partial/unpaid boundary, settled boundary, negative-paid arm,
      unknown-status arm and void arm;
    - V3 owed on paid;
    - V4 sign and owed guard;
    - V5 null source;
    - `get_invoice` dropping `as_of`;
    - `get_invoice` reading the old row.
  - **Integration marking (Codex review).** Every test that writes the
    throwaway database carries `@pytest.mark.integration`, so
    `-m "not integration"` never selects it. Settled by
    `test_database_tests_are_marked_integration`, which fails when the mark
    is removed from a database test.
- Reachability: `get_invoice` is called through `mcp.call_tool` on both
  servers. The oracle runs against the real repository on a throwaway
  schema.
- Affected surfaces: the `get_invoice` response gains fields; no other tool
  changes.
- Risk areas:
  - a derived fact that disagrees with the stored status;
  - a test fixture read as a business record;
  - a day count on a clock other than the recalculation's.
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/mcp/**`), R8.

### Deployed-config probing

N/A: no config key changes. The invoicing units that serve `get_invoice`
(8060, 8065, 8072 and the draft writer) pick this up only on an
operator-approved cutover and restart.

### Files touched

- `.github/workflows/atlas_invoicing_checks.yml`
- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/storage/repositories/invoice.py`
- `plans/PR-Invoicing-MCP-Derived-Facts.md`
- `tests/test_invoicing_mcp_read_model.py`

## Mechanism

- **Three lateral joins:**
  - `facts_state` gives `payment_state` and `is_test`;
  - `facts_owed` gives `amount_owed` from `payment_state`;
  - `facts_age` gives `days_past_due` from `amount_owed`.
  Each fact is defined once, in the order the contract derives it.
- **Open statuses** come from the receivables service's
  `OPEN_INVOICE_STATUSES`, imported at call time, so the module stays
  importable for migration probes.
- **`as_of`** defaults to `date.today()`, the clock that
  `_recalculate_invoices` uses to set `overdue`.
- **One statement:** `get_invoice_record` selects `i.*` and the four facts
  together.
- `mechanism: one closed SQL CASE set at the repository that owns the
  invoices table | strongest available at this owner (the facts depend on
  as_of, so they cannot be stored or generated columns) | justified`.
- `restriction: none added`.

## Intentional

- **Negative `amount_paid` on an open invoice is `unknown`.**
  - V2 has no arm for it, because `unpaid` requires `amount_paid = 0`.
  - Closure declaration 3 says a row no state describes is never folded into
    a known state.
  - The only writer of `amount_paid`, the receivables recalculation, sums
    payment allocations.
  - The oracle pins this case, and the operator is told in the PR.
- **`get_invoice` gains a top-level `as_of`,** because V4 says every
  response that carries day counts reports the date it used.
- **`is_test` is `source = 'test'` exactly,** with no matching on names or
  void reasons (V5).

## Deferred

- Part 2: L1 to L5 for `list_invoices` and `search_invoices`, and their
  single registration on the read-only server.
- Part 3: `list_pending_drafts`.
- Slices 2 and 3 of the contract.
- Parked hardening: none.

## Verification

- pytest with `ATLAS_RECEIVABLES_TEST_DATABASE_URL` on a throwaway cluster
  (127.0.0.1:55439), over:
  - `tests/test_invoicing_mcp_read_model.py`;
  - `tests/test_invoicing_mcp_outage_reporting.py`;
  - `tests/test_invoicing_readonly_mcp.py`;
  - `tests/test_invoicing_draft_writer_mcp.py`;
  - `tests/test_mcp_shared_database.py`;
  - `tests/test_invoicing_restore_voided_invoice.py`;
  - `tests/test_invoicing_approve_and_send_selection.py`;
  - `tests/test_invoicing_mcp_line_items.py`;
  - `tests/test_monthly_invoice_generation.py`;
  - `tests/test_invoice_repository.py`.
- The 11 mutation runs listed in the Review Contract.
- `python scripts/maturity_sweep.py atlas_brain/mcp ...` (ratchet).
- `python scripts/check_guard_class_closure.py --base origin/main --strict`.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_invoicing_checks.yml` | 3 |
| `atlas_brain/mcp/invoicing_server.py` | 15 |
| `atlas_brain/storage/repositories/invoice.py` | 105 |
| `plans/PR-Invoicing-MCP-Derived-Facts.md` | 185 |
| `tests/test_invoicing_mcp_read_model.py` | 308 |
| **Total** | **616** |
