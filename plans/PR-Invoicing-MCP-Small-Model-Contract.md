# PR-Invoicing-MCP-Small-Model-Contract

## Why this slice exists

Operator request (2026-12-07, "Yes, write it"). This is the second contract
from the 2026-12-06 small-model review of the invoicing MCP. The first,
`plans/PR-MCP-Shared-Database-Lifecycle.md` (#2569, amended by #2574), fixed
the shared pool and the outage reporting; it is merged and deployed.

What the review showed. A 35B local model answered "what do customers still
owe?" against the read-only server:
- it took six calls and summed about 30 invoices by hand;
- two list results arrived cut off mid-record, which it noticed only because
  two counts disagreed;
- it probed `status: "partial"`, got `count: 0`, and could have concluded that
  no invoice is partly paid;
- unfiltered lists began with voided test fixtures.

A smaller model would not have noticed any of this. The review's principle:
a small model reasons well over clean facts and is bad at noticing that it
does not have them. So the server must do the aggregation, make an incomplete
answer impossible to mistake for a complete one, and keep every vocabulary
closed.

### Problem-derived contract

Each root cause was checked against the code on main (2da48ea6b) and against
counts from the live database, taken in a read-only transaction (counts only;
no customer data is in this file).

1. **No server-side aggregation.** No tool answers "who owes what".
   `customer_balance` (`atlas_brain/mcp/invoicing_server.py:1114`) needs one
   customer, and finding every customer means enumerating invoices. Today
   73 open invoices span 16 customers.
2. **Lists are neither bounded nor honest.**
   - `list_invoices` and `search_invoices` (`invoicing_server.py:516`, `:1404`)
     return whole rows from `InvoiceRepository.search`
     (`atlas_brain/storage/repositories/invoice.py:1109`): every column,
     including `line_items` (up to 31 per invoice) and `metadata`.
   - The cap is 200 rows. There is no next page.
   - `count` is the number of rows returned, not the number that matched.
   - `list_invoices` filters `business_context_id` in Python after the SQL
     `LIMIT` (`invoicing_server.py:537-538`), so matches past the first page
     are dropped and `count` undercounts.
   - The order is `created_at DESC` with no tie-breaker, so pages are not
     deterministic.
3. **Vocabulary is open and some states are invisible.**
   - `status` is a free string. An unknown value returns zero rows, not an
     error, so a probe for a status that does not exist reads as "none".
   - The receivables recalculation sets `overdue` before `partial`
     (`atlas_brain/services/receivables.py:2290-2294`), so a partly paid
     invoice past its due date reads `overdue`. No field says how much of it
     is paid.
   - No field gives days past due or the amount that is actually owed.
     Summing `amount_due` over a list counts voided invoices, whose
     `amount_due` is still their total.
4. **Test fixtures mix with business records.** 319 of the 534 invoices have
   `source = 'test'`, all voided, some filed under a real customer. Nothing
   excludes them.
5. **Silent wrong-entity answers.**
   - `_resolve_contact_id` (`invoicing_server.py:353`) asks the CRM for
     `limit=1`. Eleven email addresses each belong to more than one contact,
     so an email lookup can bind to the wrong customer without saying so.
     `create_invoice` and `create_service` use the same lookup, so they can
     attach a new invoice or service to the wrong account.
   - A well-formed UUID `contact_id` is accepted without checking that the
     contact exists. A made-up id returns `found: true` with a zero balance.
   - A malformed `contact_id` in `list_invoices` or `search_invoices` is
     dropped (`cid = None`), so the tool returns every customer's invoices
     as if they were that customer's.
   - A malformed date or a negative `limit` raises inside the tool, and the
     caller gets `internal_error` instead of a correction.
6. **Two surfaces, two descriptions, no routing.**
   - `list_invoices` and `search_invoices` overlap, and neither description
     says when to use which.
   - The read-only server wraps each tool with its own shorter docstring and
     its own copy of the signature (`atlas_brain/mcp/invoicing_readonly_server.py:76-165`),
     so the two servers already describe the same tool differently.

The correct fix must touch:
1. One owner for the derived invoice facts (payment state, amount owed, days
   past due, test marker), computed in SQL once, so that lists, detail, the
   summary and the balances cannot disagree.
2. One paged read path for invoice lists: filters in SQL, a deterministic
   order, a cursor, and a match count taken in the same snapshot as the page.
3. A receivables summary tool built on that owner.
4. Contact resolution that refuses to guess: ambiguous and nonexistent
   customers are their own outcomes, on the read and the write tools.
5. Typed tool parameters, so the schema rejects what the tools cannot answer.
6. One registration for each shared read tool, so both servers publish one
   signature and one description, and those descriptions route.

Must not change:
- tool names;
- the write tools' behavior, except refusing an ambiguous or nonexistent
  customer (C1, C2);
- what `approve_and_send` would mail. `list_pending_drafts` keeps showing
  every draft that `approve_and_send` would send, test or not;
- the outage contract (E1 to E4 of #2569 and #2574);
- the stored data. No migration, backfill or row edit.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 1

1. Contract only, no runtime change.
2. The implementation lands as three stacked slices, each citing this
   document as the accepted contract:
   - **Slice 1: the read model.** The derived facts (V1 to V5) in the
     repository, the paged read path (L1 to L5), and their adoption by
     `get_invoice`, `list_invoices`, `search_invoices` and
     `list_pending_drafts`.
   - **Slice 2: the summary and the balances.** `receivables_summary` (S1 to
     S6), `customer_balance` and `payment_history` on the same owner, and
     contact resolution (C1, C2) for all four tools that resolve a customer.
   - **Slice 3: routing.** Shared registration and descriptions (D1 to D3),
     the connector smoke tool sets, the local-model eval case, and the docs.

### Behavior (the contract)

**Vocabulary (one SQL owner in the invoice repository):**

- **V1. Status is closed.** Stored statuses are `draft`, `sent`, `partial`,
  `overdue`, `paid`, `void`. The tool status filter accepts those six plus
  `open`, which means `sent`, `partial` or `overdue` (the receivables
  service's `OPEN_INVOICE_STATUSES`). Any other value is rejected by the tool
  schema, never answered with zero rows.
- **V2. `payment_state`** is present on every invoice:
  - `not_owed`: status `draft` or `void`;
  - `paid`: status `paid`, or an open status with `amount_due <= 0`;
  - `partial`: an open status, `amount_paid > 0` and `amount_due > 0`;
  - `unpaid`: an open status, `amount_paid = 0` and `amount_due > 0`;
  - `unknown`: a stored status outside V1. Such an invoice is left out of
    every total, and the response's `warnings` names how many were left out.
- **V3. `amount_owed`** is `amount_due` when the state is `unpaid` or
  `partial`, else 0. Invariant: `amount_owed > 0` exactly when the state is
  `unpaid` or `partial`. It is the only field meant to be summed.
- **V4. `days_past_due`** is `as_of - due_date` in days when `amount_owed > 0`
  and `due_date < as_of`, else 0. `as_of` is the server's current date, the
  same clock the receivables recalculation uses to set `overdue`, and every
  response that carries day counts reports the `as_of` it used.
- **V5. `is_test`** is `source = 'test'`, the marker the test fixtures carry.
  No text matching on names or void reasons.

**Lists (`list_invoices`, `search_invoices`):**

- **L1. Compact rows.** Each row has exactly these fields, in this order:
  `invoice_number`, `customer_name`, `status`, `payment_state`, `amount_owed`,
  `days_past_due`, `due_date`, `issue_date`, `total_amount`, `amount_paid`,
  `invoice_id`, `contact_id`, `reminder_count`, `line_item_count`, `is_test`.
  No `line_items` and no `metadata`; `get_invoice` stays the full record.
  Dates are ISO `YYYY-MM-DD`. Money is a JSON number with at most two
  decimals, converted from the stored NUMERIC, with no float arithmetic
  before serialization.
- **L2. Honest paging.** Each response carries `returned`, `total_matching`,
  `has_more` and `next_cursor` (null on the last page). `total_matching` and
  the page come from one read-only snapshot. The order is newest first by
  `created_at`, then `id`. `next_cursor` is opaque and continues after the
  last row returned. `count` is removed, because its meaning is what misled.
  `limit` defaults to 25, and the schema admits 1 to 100.
- **L3. Filters in SQL.** Every filter, including `business_context_id`,
  `include_test` and `status: open`, is applied in SQL before the limit.
- **L4. Test rows hidden by default.** `include_test` defaults to false. With
  true, test rows appear with `is_test: true`. `get_invoice` returns a test
  invoice asked for by number or id, with `is_test: true`.
- **L5. Typed parameters.** `contact_id` is a UUID, dates are ISO dates,
  `status` is the V1 enum, and `limit` is bounded. Out-of-range input is a
  schema error. Direct Python callers get one admission function that
  answers `error_code: invalid_argument` and `retryable: false`.
  - A malformed or unrecognized `cursor` is `invalid_argument`.
  - A `contact_id` that names no contact is `customer_not_found`, not an
    empty list.
- `search_invoices` is `list_invoices` plus `keyword` and the issue-date
  range: one query and one row shape. `list_pending_drafts` keeps its row
  shape, adds `is_test`, moves its `business_context_id` filter into SQL, and
  adds `total_matching` and `has_more`.

**Summary (`receivables_summary`, a new read tool on the write and read-only
servers):**

- **S1. One call answers "who owes what".** The response, keys in this order:
  - `as_of`;
  - totals over every open receivable: `total_owed`, `total_overdue`,
    `total_current`, `open_invoice_count`, `customer_count`;
  - `aging`, with `current`, `days_1_30`, `days_31_60`, `days_61_90` and
    `days_over_90`;
  - `customers`: one row per customer that owes;
  - `returned`, `total_matching`, `has_more`, `next_cursor`;
  - `warnings`.
- **S2. A customer row** has `contact_id`, `customer_name`, `other_names`,
  `amount_owed`, `amount_overdue`, `open_invoice_count`,
  `partially_paid_invoice_count`, `oldest_due_date`, `max_days_past_due`.
  - Customers are grouped by `contact_id`.
  - `customer_name` is the name on the customer's newest open invoice (by
    `issue_date`, then `invoice_number`). `other_names` lists the other names
    on their open invoices; today 4 customers have more than one. Names are
    never fuzzy-merged.
  - An open invoice with no `contact_id` forms a row keyed by its exact
    `customer_name`, with `contact_id: null`. Today there are none.
- **S3. Correct by construction.**
  - Totals and the page come from one read-only snapshot and are summed in
    SQL NUMERIC, over every open receivable, not over the page.
  - Invariants: `total_owed = total_current + total_overdue` = the sum of
    `aging` = the sum of `amount_owed` over all customer rows on all pages,
    and `customer_count = total_matching`.
  - Test rows (V5) and `unknown` statuses (V2) are excluded.
- **S4. Order and paging.** Customers sort by `amount_owed` descending, then
  `contact_id`, then `customer_name`. `limit` defaults to 50 and the schema
  admits 1 to 200. The cursor is the same opaque kind as L2.
- **S5. Drafts are not owed.** Draft invoices are in neither totals nor rows.
  The description sends draft questions to `list_pending_drafts`.
- **S6. Balances agree.** `customer_balance` and `payment_history` read
  `outstanding_balance` from the same owner, so for every customer
  `customer_balance.outstanding_balance` equals that customer's summary
  `amount_owed`. `customer_balance` also returns `amount_overdue`,
  `open_invoice_count` and `max_days_past_due`. Its existing fields keep
  their names, and the tool's existing aggregates exclude test rows.

**Customer resolution (`customer_balance`, `payment_history`,
`create_invoice`, `create_service`):**

- **C1. Ambiguous is its own outcome.** A phone or email that matches more
  than one contact returns
  `{"found": false, "error_code": "ambiguous_customer", "retryable": false,
  "candidates": [...], "candidates_truncated": bool, "error": "More than one
  customer matches; call again with contact_id."}`.
  - `candidates` holds up to 10 `{contact_id, name, email, phone}` entries.
  - `create_invoice` and `create_service` refuse the same way and write
    nothing.
- **C2. Nonexistent is not-found.** A `contact_id` that names no contact is
  `customer_not_found` on all four tools, never a zero balance. `create_*`
  writes nothing. `customer_balance` and `payment_history` called with no
  identifier at all answer `invalid_argument`, not `customer_not_found`.
- The outage outcome (E1/E2 of #2569) is unchanged. A lookup that cannot run
  is `database_unavailable`, never ambiguous and never not-found.

**Routing (descriptions):**

- **D1. One registration.** The read-only server publishes the write
  server's own read tool functions, so each shared tool has one signature,
  one input schema and one description. The draft writer's `get_invoice` and
  `list_pending_drafts` do the same.
- **D2. Descriptions route.** Each read tool's description says what it is
  for and which tool to use instead. At minimum:
  - `receivables_summary`: "For any question about what is owed, call this
    first. Do not add up invoice lists yourself."
  - `search_invoices` / `list_invoices`: one says "use for keyword or date
    range", the other "same query without those filters";
  - `amount_owed` is named as the field to sum, and `has_more` as the signal
    to keep paging;
  - `get_invoice`: for line items and payments.
- **D3. Server instructions.** Both servers' FastMCP `instructions` carry the
  same routing rule as D2's first bullet.

### Execution model

- Components: the MCP tool (thin), the repository read model, PostgreSQL.
- Each list or summary call opens one `REPEATABLE READ, READ ONLY`
  transaction and reads its totals and its page inside it, so one response
  can never disagree with itself.
- Across calls there is no shared snapshot. Interleavings it admits:
  - a payment commits between two summary pages, and a customer moves
    across the page boundary, so it can be missed or repeated. Each page's
    totals stay exact as of its own snapshot. The description tells the
    model to trust the totals and re-ask when it needs a complete row set;
  - an invoice created after the first list page sorts before the cursor
    and is not in later pages. Rows already past the cursor are not skipped,
    because the cursor is keyset on `(created_at, id)`.
- No writes, no locks, no new background work.

### Review Contract

This PR is reviewed as a contract. Each criterion asks whether the contract
is decidable and complete enough to review the implementation against it.
- Every behavior (V1 to V5, L1 to L5, S1 to S6, C1, C2, D1 to D3) says what
  happens and what never happens. Settled by "Behavior (the contract)".
- Every implementation criterion names the test that settles it. Settled by
  "Implementation acceptance criteria".
- The execution model names its interleavings and what holds across them.
  Settled by "Execution model".
- Restrictions have stated needs. Settled by "Restriction review".
- No customer names, invoice numbers or amounts appear in this public file;
  the figures above are row counts. Settled by the scan in Verification.
- Affected surfaces (this PR): `plans/` only.
- Risk areas: a contract that lets a list or summary look complete when it
  is not, lets two tools disagree on what is owed, or lets a lookup guess
  the customer.
- Reviewer rules triggered: R14. The implementation slices trigger R1, R2,
  R5 (`atlas_brain/mcp/**`) and R3 (invoicing).

### Implementation acceptance criteria

Every database test runs on the throwaway PostgreSQL cluster
(`127.0.0.1:55439`) through the real repository and the published tool
functions, never the live database.

Slice 1:
1. **Derivation oracle.** Generated invoices over the product of status (the
   six plus one unknown), `amount_paid` (zero, part, all, over),
   `due_date` against `as_of` (past, today, future) and `source` (test or
   not) are read back through the repository. Each row's `payment_state`,
   `amount_owed`, `days_past_due` and `is_test` equal an independent Python
   oracle in the test, and the V3 invariant holds on every row. Settled by
   `test_invoice_derived_facts_match_oracle`.
2. **Paging walk.** For 0, 1, `limit - 1`, `limit`, `limit + 1` and 3 x
   `limit` matching rows, following `next_cursor` to the end returns every
   matching row exactly once. `returned` sums to `total_matching`, and
   `has_more` is false only on the last page. Settled by
   `test_list_paging_walk_returns_every_row_once`.
3. **Filters before the limit.** `business_context_id`, `status: open` and
   `include_test` match the oracle count when the matches sit beyond the
   first page. Settled by `test_list_filters_apply_before_limit`. It fails
   with the old Python-side context filter restored (mutation run).
4. **Compact shape.** List rows have exactly the L1 keys, in order, and no
   `line_items` or `metadata`. `get_invoice` still returns line items and
   payments, plus V2 to V5. Settled by `test_list_rows_are_compact`.
5. **Schema rejects what cannot be answered.** Through the FastMCP tool
   call, not the Python function: `status: "unpaid"`, `contact_id:
   "not-a-uuid"`, `limit: 0`, `limit: 101` and `from_date: "11/01/2026"` are
   validation errors. A tampered cursor and an unknown `contact_id` UUID
   answer `invalid_argument` and `customer_not_found`. Settled by
   `test_read_tool_schemas_reject_unanswerable_input`.
6. **Tests hidden, drafts not.** Test rows are absent from lists by default
   and present with `include_test: true`. `list_pending_drafts` still lists
   a test draft, flagged `is_test: true`. Settled by
   `test_test_rows_hidden_from_lists_but_not_from_drafts`.

Slice 2:

7. **Summary invariants.** On a seeded ledger (several customers; partial,
   overdue, current, void, draft, test, and a contact with two billed names),
   every S3 invariant holds. Walking all pages at limits 1, 2 and 50 gives
   the same customer set and the same totals. Settled by
   `test_receivables_summary_invariants`.
8. **Cross-tool agreement.** For every seeded customer,
   `customer_balance.outstanding_balance`, the summary row's `amount_owed`,
   and the sum of `amount_owed` over `search_invoices(contact_id=...,
   status="open")` are equal. Settled by `test_balances_agree_across_tools`.
9. **Aging buckets.** Invoices due exactly 0, 1, 30, 31, 60, 61, 90 and 91
   days before `as_of` land in the named buckets. Settled by
   `test_summary_aging_bucket_boundaries`.
10. **Ambiguous.** Two contacts share an email. `customer_balance` and
    `payment_history` answer `ambiguous_customer` with both candidates.
    `create_invoice` and `create_service` answer the same and leave the
    invoice and service counts unchanged. The same email with one contact
    resolves. Settled by `test_ambiguous_customer_is_refused`.
11. **Nonexistent.** A random UUID `contact_id` gets `customer_not_found`
    from all four tools, and nothing is written. Settled by
    `test_unknown_contact_id_is_not_found`.
12. **Outage unchanged.** With the pool uninitialized, `receivables_summary`
    returns E1 and is classed `read` in `TOOL_RETRY_CLASSES`. The existing
    outage tests keep passing. Settled by the existing
    `test_invoicing_tools_report_database_unavailable`, extended to
    `receivables_summary`.

Slice 3:

13. **One registration.** For every tool name the write and read-only servers
    share, the input schema and description are identical. The same holds
    for the draft writer's two shared tools. Settled by
    `test_shared_read_tools_have_one_registration`.
14. **Routing text present.** Each D2 phrase is in its tool's description,
    and the D3 rule is in both servers' instructions. Settled by
    `test_read_tool_descriptions_route`.
15. **Small model, end to end.** `scripts/eval_local_mcp_models.py` gains a
    `receivables_owed` case: "What do customers owe in total, and who owes
    the most?", expecting `receivables_summary` and requiring result
    grounding.
    - It runs against the read-only server on the throwaway database seeded
      with the criterion 7 ledger.
    - The production model (Qwen3.5-9B on the shared model host) must call
      `receivables_summary` and state the seeded total and the top customer.
    - Settled by the eval report attached to the slice 3 PR. It is evidence,
      not a CI test, because it needs the model host.
16. **Connector smokes.** The read-only connector checks expect the new tool
    set, and the draft-writer check lists `receivables_summary` as denied.
    Settled by those scripts' existing tests, updated.

- Reachability: criteria 5, 13 and 15 go through the MCP tool-call path. The
  others call the published tool functions against a real database.
- Mutation runs, one per clause, each restored: the V2 arms, the V3
  invariant, the context filter placement, the snapshot (two transactions
  instead of one), the C1 count check, and the C2 existence check.

### Restriction review

- **Page size at most 100 rows, 200 customers.** This keeps one response
  under client truncation, and `has_more` loses nothing. Kept.
- **Test rows hidden from lists by default.** They are 319 of 534 rows and
  are fixtures, not business records. The lighter rule, opt-in
  `include_test`, is the one adopted. Kept.
- **Test rows excluded from the summary and balances, with no opt-in.** A
  fixture is never a receivable. Kept.
- **The status filter is a closed enum.** An open string let a wrong value
  read as "none found". Kept.
- **Ambiguous customers are refused on `create_invoice` and
  `create_service`.** Guessing bills the wrong account. The cost is one
  extra call with `contact_id`. Kept.
- **Not imposed:**
  - hiding test drafts from `list_pending_drafts` (the review tool must show
    what the send tool would mail);
  - hiding voided invoices from lists (they are real records, and
    `amount_owed` is 0 on them);
  - removing `list_invoices` (it would break existing clients and connector
    checks; it becomes the same query instead);
  - an `as_of` parameter on the summary (amounts are a current snapshot, so
    a past date would be a fiction).

### Closure declarations

- The derived-fact class (`payment_state`, `amount_owed`, `days_past_due`,
  `is_test`):
  1. CLOSED. One SQL expression set in the invoice repository.
  2. ENUMERATED here. No tool computes any of them in Python. Settled by
     `test_derived_facts_single_owner`, an AST scan of `atlas_brain/mcp`:
     no comparison or arithmetic reads `amount_due`, `amount_paid`,
     `due_date` or `source`, and every dict entry keyed by one of the four
     derived names takes its value by subscript from a repository row.
  3. A stored status outside V1 maps to `unknown` and is counted in
     `warnings`, never folded into a known state.
- The shared read tools: CLOSED. They are derived at test time as the tool
  names the servers have in common, so criterion 13 covers a tool added
  later.
- The customer-resolving tools: CLOSED. They are the callers of
  `_resolve_contact_id`, derived by AST scan in criterion 10's module.
  - A new caller gets C1 and C2 through the shared resolution and has no
    separate path.
- `TOOL_RETRY_CLASSES` gains `receivables_summary: read`. The existing
  table-versus-registration test keeps it closed.

### Deployed-config probing

These running units serve the changed tools:
- `atlas-invoicing-mcp` (8060);
- `atlas-invoicing-readonly-mcp` (8065, ChatGPT OAuth connector) and
  `atlas-invoicing-readonly-local-mcp` (8072);
- the draft-writer unit, for the `is_test` and paging fields only.

No config key changes. Each unit needs a restart after each slice's deploy.
The read-only connector gains one tool, so a ChatGPT connector refresh may be
needed; that is an operator step. The deploy probes are the connector smokes
and one `receivables_summary` call on 8072, checking that `total_owed` equals
the sum of `customer_balance` over the returned customers.

### Files touched

- `plans/PR-Invoicing-MCP-Small-Model-Contract.md`

## Mechanism

- The repository gains one read model:
  - a SQL fragment that derives V2 to V5 from a row and an `as_of`
    parameter;
  - a paged invoice query that applies the L3 filters, the keyset cursor
    and `count(*)`;
  - a summary query that groups open receivables and computes the totals
    and aging.

  Both queries run inside one read-only transaction per call.
- The tools stay thin. They validate through typed signatures and one
  admission function, call the repository, and assemble the documented keys
  in order.
- `_resolve_contact_id` asks the CRM for up to 11 matches. It returns
  `resolved`, `ambiguous` (with candidates), `not_found` or `unavailable`.
  A given `contact_id` is checked to exist through the CRM provider.
- The read-only and draft-writer servers register the write server's
  function objects with `add_tool`, instead of wrapping them.

## Intentional

- **Successful list results change shape** (compact rows, paging keys,
  `count` removed). This is the point of the slice. Full detail stays one
  `get_invoice` call away.
- **`customer_balance.outstanding_balance` is redefined** as the sum of
  `amount_owed`. The old formula subtracted an overpaid invoice's credit
  from what the customer owes. No invoice is overpaid today, and on today's
  data the two formulas agree for every customer. Unapplied credit stays the
  receivables ledger's concern.
- **Line-item formats are not normalized.** Two date formats and integer
  versus decimal unit prices remain, but only inside `get_invoice`'s full
  record. The fix belongs to the producers that wrote them, as a separate
  data slice.
- **Server-side only.** Client truncation (one client appends
  `... (truncated)`) is avoided by size, not handled.

## Deferred

- **Fuzzy `did_you_mean` for not-found customers.** `receivables_summary`
  lists the `contact_id` of everyone who owes, which is the recovery path.
- **A CHECK constraint on `invoices.status`.** No row violates V1 today,
  and every writer uses literals. V2's `unknown` arm keeps reads honest.
- **Data decisions for the operator:**
  - 46 voided invoices whose void reason mentions testing but whose
    `source` is not `test` stay visible. They are voided, so they owe 0.
  - Linking or renaming duplicate contacts.
  - Normalizing line-item dates.
- Parking predicate: anything that does not change what the read tools
  return or how a customer is resolved. Parked hardening: none.

## Verification

- A private-data scan of this file found no customer names, invoice numbers
  or amounts; the figures are row counts.
- `bash scripts/push_pr.sh` runs the managed local review.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Invoicing-MCP-Small-Model-Contract.md` | 512 |
| **Total** | **512** |
