# PR-Invoicing-MCP-Paged-Invoice-Lists

## Why this slice exists

Slice 1, part 2 of 3, of the accepted contract
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575, accepted by the
operator on 2026-12-07). Part 1 (`plans/PR-Invoicing-MCP-Derived-Facts.md`)
put the derived invoice facts in one SQL owner. This part puts
`list_invoices` and `search_invoices` on that owner, with compact rows and
honest paging (L1 to L5). Part 3 moves `list_pending_drafts`.

### Problem-derived contract

- Root cause (contract root causes 2, 3 and 5):
  - The list tools return whole rows, line items and metadata included, up
    to 200 per call, with no next page.
  - `count` is the page size, not the number of matches.
  - `list_invoices` filters `business_context_id` in Python after the SQL
    `LIMIT`.
  - The order has no tie-breaker.
  - `status` is a free string, so an unknown value reads as "none found".
  - A malformed `contact_id` is dropped, so the tool returns every
    customer's invoices. A made-up UUID returns an empty list.
- The correct fix must touch:
  - one paged read path in the repository: filters in SQL, a deterministic
    keyset order, and a match count read in the same snapshot as the page;
  - typed tool parameters, with one admission for direct callers;
  - a contact-existence check;
  - one registration of the shared tools on the read-only server, so the
    connector sees the same parameters.
- Must not change: tool names, the stored data, `approve_and_send` (it keeps
  `InvoiceRepository.search`), and the outage contract E1 to E4.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 9

1. `atlas_brain/storage/repositories/invoice.py`:
   - `INVOICE_STATUSES`, `INVOICE_STATUS_OPEN` and `INVOICE_STATUS_FILTERS`
     (V1);
   - `InvoiceQuery`, which refuses a status outside V1 or `open`;
   - `InvoicePage` and `_compact_row` (L1);
   - `_query_conditions`, every filter as SQL (L3);
   - `list_invoice_page`: count and page in one `REPEATABLE READ, READ
     ONLY` transaction, keyset on `(created_at, id)` descending, `limit + 1`
     rows to decide `has_more` (L2).
2. `atlas_brain/mcp/invoicing_server.py`:
   - `InvoiceStatusFilter` (a `Literal` over the repository's vocabulary),
     `InvoiceListLimit` (1 to 100; `_refuse_boolean` refuses JSON true and
     false) and `IsoDate` (`_iso_date` admits only `YYYY-MM-DD`);
   - `_admit_arguments`, which validates a direct call against FastMCP's own
     argument model for the tool;
   - `_encode_cursor`, `_decode_cursor` and `_cursor_position`, the one
     admission of a list cursor: an opaque cursor bound to the query that
     issued it;
   - `_unknown_contact_json`, which answers `customer_not_found` for a
     `contact_id` that names no contact;
   - `list_invoices` and `search_invoices` on `_invoice_list_json`, with
     descriptions that route between them. `search_invoices` gains
     `business_context_id` (one query, one row shape).
3. `atlas_brain/mcp/invoicing_readonly_server.py`: `get_invoice`,
   `list_invoices` and `search_invoices` are the write server's own
   functions (`add_tool`).
4. Tests:
   - `tests/test_invoicing_mcp_read_model.py` gains the list criteria;
   - `tests/test_invoicing_readonly_mcp.py`: the delegation test becomes a
     single-registration test;
   - `tests/test_invoicing_mcp_outage_reporting.py`: the list
     internal-error payload loses `count`;
   - `tests/test_mcp_shared_database.py`: its list liveness probe expects
     the paged shape.

### Review Contract

- Acceptance criteria (contract numbering):
  - **1, oracle, list half.** The 315 seeded invoices are also read through
    `list_invoice_page` (including test rows), and every row's facts equal
    the oracle. Settled by `test_invoice_derived_facts_match_oracle`.
  - **2, paging walk.**
    - Matching rows: 0, 1, 3, 4, 5 and 12, with limit 4 and half of the rows
      sharing one `created_at`.
    - On the write and read-only servers, following `next_cursor` returns
      every row exactly once. `returned` sums to `total_matching`.
    - `has_more` is false only on the last page, and the walk takes exactly
      `ceil(count / limit)` pages.
    - Settled by `test_list_paging_walk_returns_every_row_once`.
  - **Snapshot.** A probe pool commits one more matching invoice right after
    the count runs. That response still has `returned == total_matching`
    (3), and the next call sees 4. Settled by
    `test_list_count_and_page_share_one_snapshot`.
  - **3, filters before the limit.** With ten newer non-matching rows first,
    each probe's `total_matching` and walk equal the oracle count:
    - `business_context_id`;
    - `status: open`;
    - `include_test` with a context;
    - `keyword` with a date range.

    Settled by `test_list_filters_apply_before_limit`.
  - **4, compact rows.** Each row's keys are exactly L1, in order (written
    out in the test). Money is a number and dates are ISO. Settled by
    `test_list_rows_are_compact`.
  - **5, schema.**
    - Through `mcp.call_tool` on both servers, each of these is a validation
      error: `status: unpaid`, a malformed `contact_id`, `limit` 0 and 101,
      and `from_date: 11/01/2026`. Settled by
      `test_read_tool_schemas_reject_unanswerable_input`.
    - A tampered cursor and a cursor from another query answer
      `invalid_argument`. An unknown `contact_id` answers
      `customer_not_found` on both list tools. A direct Python call with a
      bad status, `contact_id`, `limit` or date answers `invalid_argument`.
      Settled by `test_read_tools_answer_bad_cursor_and_unknown_customer`.
  - **6, list half.** Test rows are hidden by default and shown flagged with
    `include_test`. Settled by `test_test_rows_hidden_from_lists`.
  - **Integration marking.** Every new database test carries
    `@pytest.mark.integration`, which part 1's
    `test_database_tests_are_marked_integration` enforces for the whole
    file. With `-m "not integration"`, only the schema and closure tests run.
  - **Guard class closure (docs/GUARD_CLASS_CLOSURE.md requirement 3).**
    - `test_argument_admission_closes_the_class` generates, on both
      servers, tool families x arguments x admit/refuse tokens x containers
      (scalar, list, object, JSON list text). It compares FastMCP's own
      boundary (pre-parse, then the argument model) and `_admit_arguments`
      with an oracle from the contract: only a bare admitted token passes.
    - `test_cursor_admission_closes_the_class` generates payload-field tokens
      x representations x issuing query. Only base64url (padding optional)
      of a well-formed payload for this query is admitted, at its position.
    - Writing the grammar found two gaps, now fixed:
      - JSON `true`/`false` read as `limit` 1/0, and dates admitted
        timestamps, datetimes, week dates and compact dates;
      - a cursor with `"v": true` passed the version check.
    - Ten guard mutants (boolean limit, date regex, datetime objects,
      untyped dates, open-string status, cursor version, timezone, kind,
      fingerprint, lax base64) each fail these tests.
  - **Mutation runs.** Each mutant fails its test:
    - V2 to V5, as in part 1;
    - the context filter moved after the limit;
    - the count read outside the page's snapshot;
    - the tie-breaker dropped;
    - `total_matching` set to the page size;
    - `has_more` off by one;
    - test rows shown by default;
    - admission skipped;
    - the existence check skipped;
    - the cursor not bound to its query;
    - the L1 key order swapped.
- Reachability: criteria 2, 4, 5 and 6 go through `mcp.call_tool`;
  criterion 2 on both servers.
- Affected surfaces: `list_invoices` and `search_invoices` responses and
  schemas on the write and read-only servers. `get_invoice` is now
  registered once on the read-only server.
- Risk areas:
  - a response that looks complete when it is not;
  - a page that repeats or skips a row;
  - a filter that reads as "none found";
  - one customer's id answering with another's invoices.
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/mcp/**`), R8, R14
  (admission).

### Boundary-change enumeration

- Boundary path/seam: `_admit_arguments` and the typed signatures (argument
  admission); `_cursor_position` (cursor admission); `_unknown_contact_json`.
- Replaced-path behaviors:
  - a malformed `contact_id` used to be dropped and is now refused;
  - an unknown status used to return zero rows and is now refused;
  - a negative or over-large `limit` used to be clamped or to raise inside
    the tool, and is now refused.
- Caller x input shape:
  - MCP call x {every bad value in criterion 5};
  - direct call x {bad status, `contact_id`, `limit`, date};
  - cursor x {tampered, foreign query, empty}.

### Deployed-config probing

N/A: no config key changes. Units 8060, 8065 and 8072 serve these tools and
pick this up on an operator-approved cutover and restart. The read-only
connector's two list tools gain parameters, so a ChatGPT connector refresh
may be needed; that is an operator step.

### Files touched

- `atlas_brain/mcp/invoicing_readonly_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/storage/repositories/invoice.py`
- `plans/PR-Invoicing-MCP-Paged-Invoice-Lists.md`
- `tests/test_invoicing_mcp_outage_reporting.py`
- `tests/test_invoicing_mcp_read_model.py`
- `tests/test_invoicing_readonly_mcp.py`
- `tests/test_mcp_shared_database.py`

## Mechanism

- **Typed signatures.** FastMCP publishes and enforces them: the status
  enum, `UUID`, `date`, a bounded `int`. A direct Python call gets the same
  model through `func_metadata(tool).arg_model`, so the MCP path and the
  direct path cannot drift.
- **The cursor** is base64url JSON carrying a version, a kind, a 16-hex
  fingerprint of the query's filters, and the `(created_at, id)` keyset
  position. It is decoded with strict base64 validation.
- **The repository** builds one WHERE list for the count and the page. It
  adds the keyset condition to the page only, and reads both inside one
  read-only, repeatable-read transaction.
- `mechanism: typed tool signatures enforced by FastMCP (enum, UUID, date,
  bounded int), with the same arg model re-run for direct calls | strongest
  available at this owner | justified`.
- `restriction: page at most 100 rows (contract L2; has_more loses nothing)
  | kept. Test rows hidden unless include_test (contract L4) | kept. Cursor
  usable only with the filters that issued it | kept: following it with
  other filters would silently return part of a different list.`
- `boundary-probe:`
  - should pass and did: `limit` 1 and 100, `include_test: "true"`,
    `status: open`, a string UUID on a direct call, an upper-case UUID, and
    a numeric keyword;
  - should fail and did: `limit` 0 and 101, `status: Open`, `limit` 101 on
    a direct call, and an empty cursor;
  - `limit: true` was admitted as 1 by pydantic's lax `int`. Writing the
    grammar showed that, and `_refuse_boolean` now refuses it. Numeric text
    such as `"25"` stays admitted, because its meaning is the same number.

## Intentional

- **Successful list results change shape.** Rows are compact, and
  `as_of`, `returned`, `total_matching`, `has_more` and `next_cursor` are
  added. `count` is removed. Full detail is one `get_invoice` call away.
- **`limit` defaults to 25** (was 50, silently capped at 200).
- **Date filters are `YYYY-MM-DD` only,** as the descriptions already said.
  A date and time, a timestamp or a week date is refused, not reinterpreted.
- **`search_invoices` gains `business_context_id`,** because the contract
  makes it `list_invoices` plus keyword and dates.
- **Refusals carry no list keys.** `invalid_argument` and
  `customer_not_found` return `success: false`, `error_code`,
  `retryable: false` and `error`, so they cannot be read as an empty list.
- **The list internal-error payload keeps `invoices: []`** and drops
  `count`, the removed field.

## Deferred

- Part 3: `list_pending_drafts` (typed parameters, SQL context filter,
  `is_test`, honest totals), and its single registration on the read-only
  and draft-writer servers.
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
  - `tests/test_invoice_repository.py`;
  - `tests/test_eval_local_mcp_models.py`.
- The mutation runs listed in the Review Contract.
- The boundary probe listed under Mechanism.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/mcp/invoicing_readonly_server.py` | 46 |
| `atlas_brain/mcp/invoicing_server.py` | 366 |
| `atlas_brain/storage/repositories/invoice.py` | 164 |
| `plans/PR-Invoicing-MCP-Paged-Invoice-Lists.md` | 276 |
| `tests/test_invoicing_mcp_outage_reporting.py` | 1 |
| `tests/test_invoicing_mcp_read_model.py` | 409 |
| `tests/test_invoicing_readonly_mcp.py` | 31 |
| `tests/test_mcp_shared_database.py` | 6 |
| **Total** | **1299** |
