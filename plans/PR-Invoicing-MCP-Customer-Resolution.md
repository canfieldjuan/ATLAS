# PR-Invoicing-MCP-Customer-Resolution

## Why this slice exists

Slice 2, part B of 2, of the accepted contract
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575; the operator said
"Yes start" for slice 2 on 2026-12-08). Part A (#2581) added
`receivables_summary`. This part makes the balances agree with it (S6) and
makes customer resolution refuse to guess (C1, C2).

### Problem-derived contract

- Root cause (contract root causes 3 and 5):
  - `customer_balance` and `payment_history` each compute
    `outstanding_balance` with their own formula (`total_amount -
    amount_paid`), so they can disagree with the lists and the summary, they
    subtract an overpaid invoice's credit, and they count test fixtures.
  - `_resolve_contact_id` asks the CRM for `limit=1`, so a phone or email
    that several contacts share silently binds to one of them, on the read
    tools and on `create_invoice` and `create_service`.
  - A well-formed `contact_id` is accepted without checking that the
    contact exists, so a made-up id reads as a customer with a zero balance,
    and a malformed one is silently replaced by the phone or email match.
- The correct fix must touch:
  - the two repository balance reads, moved onto `_derived_facts_sql()`;
  - `_resolve_contact_id`, the one lookup all four tools share, so each
    outcome (resolved, ambiguous, not found, nothing to look up,
    unavailable) is distinct;
  - the four tools, to answer each outcome.
- Must not change: the tools' names and parameters, the not-found payload
  of the read tools, `create_invoice` creating an invoice with no contact
  when a phone or email matches nobody, the outage contract (E1 to E4), and
  the stored data.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 5

1. `atlas_brain/storage/repositories/invoice.py`:
   - `get_customer_balance` sums `amount_owed` from the derived facts and
     adds `amount_overdue`, `open_invoice_count`, `max_days_past_due` and
     the `as_of` it used; no aggregate counts a test fixture;
   - `get_payment_behavior` reads `outstanding_balance` the same way and
     leaves out test fixtures.
2. `atlas_brain/mcp/invoicing_server.py`:
   - `_ContactResolution` gains `ambiguous` (with candidates) and
     `no_identifier`, and marks a `contact_id` that names no contact;
   - `_resolve_contact_id` checks a `contact_id` through the CRM provider
     and never replaces it with a phone or email match; a phone or email
     resolves only on exactly one match;
   - `customer_balance` and `payment_history` answer through one refusal
     helper; `customer_balance` reports `as_of`;
   - `create_invoice` and `create_service` refuse an ambiguous customer and
     an unknown `contact_id` before any write.
3. Tests: `tests/test_invoicing_mcp_read_model.py` (criteria 8, 10, 11 and
   the caller closure) and `tests/test_invoicing_mcp_outage_reporting.py`
   (one test's setup).

### Review Contract

- Acceptance criteria (contract numbering):
  - **8, cross-tool agreement.** For every seeded customer with a contact,
    on the write and read-only servers, these are equal:
    `customer_balance.outstanding_balance`, `payment_history`'s
    `outstanding_balance`, the summary row's `amount_owed`, the oracle, and
    the sum of `amount_owed` over `search_invoices(contact_id, status:
    open)`. `amount_overdue`, `open_invoice_count` and `max_days_past_due`
    equal the summary row's. Settled by `test_balances_agree_across_tools`.
  - **S6, aggregates.** A customer with a partial, a paid, an overpaid open,
    a test, a void and a draft invoice gets exact figures: the test, void
    and draft rows are in no aggregate, and the overpaid invoice's credit is
    not subtracted. Settled by
    `test_balance_aggregates_leave_out_test_fixtures`.
  - **10, ambiguous (C1).** Two contacts share an email (in different
    case). All four tools answer `ambiguous_customer` with both candidates
    and `retryable: false`, and the invoice and service counts do not
    change. One match resolves by email and by phone; the chosen
    `contact_id` then works; eleven matches list ten and set
    `candidates_truncated`. Settled by `test_ambiguous_customer_is_refused`.
  - **11, nonexistent (C2).** A random UUID and a malformed `contact_id`,
    alone and beside a known email, get `customer_not_found` from all four
    tools, and nothing is written. No identifier at all is
    `invalid_argument` on the two read tools. A phone or email that matches
    nobody still creates the invoice with no contact. Settled by
    `test_unknown_contact_id_is_not_found`.
  - **Closure.** The callers of `_resolve_contact_id` are exactly the four
    tools, and `search_contacts` is called from one place. Settled by
    `test_customer_resolving_tools_are_the_four_the_contract_names`.
  - **Outage unchanged.** A lookup that cannot run is
    `database_unavailable`. The existing outage tests pass;
    `test_unsafe_writes_report_outcome_unknown` now supplies a contact that
    exists, because the existence check runs before the write it probes.
  - **Mutation runs.** Sixteen mutants, each applied, run and restored,
    each failing a test:
    - the balance counting test rows, using the old formula, counting
      everything as overdue, and counting every invoice as open;
    - the history using the old formula, and counting test rows;
    - the first match winning; the `contact_id` unchecked; an unknown id
      falling back to the email; no identifier read as not-found;
    - `create_invoice` ignoring ambiguity, and dropping an unknown id;
    - `create_service` ignoring ambiguity; the read tools ignoring it;
    - truncation not reported; the candidate list uncapped.
- Reachability: every test goes through `mcp.call_tool`.
- Affected surfaces: `customer_balance`, `payment_history`,
  `create_invoice` and `create_service` on the write server, and the first
  two on the read-only servers.
- Risk areas:
  - an invoice or service attached to the wrong customer;
  - a balance that disagrees with the summary;
  - a write refused that used to succeed (see Intentional).
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/mcp/**`), R8, R14.

### Deployed-config probing

N/A: no config key changes. Units 8060, 8065 and 8072 pick this up on an
operator-approved cutover and restart.

### Files touched

- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/storage/repositories/invoice.py`
- `plans/PR-Invoicing-MCP-Customer-Resolution.md`
- `tests/test_invoicing_mcp_outage_reporting.py`
- `tests/test_invoicing_mcp_read_model.py`

## Mechanism

- **Balances.** Both reads join `_derived_facts_sql()` and sum
  `facts_owed.amount_owed`, so they cannot disagree with the lists or the
  summary. `total_invoiced` and `total_paid` keep their meaning (every
  invoice that is not void or draft) and leave out test fixtures.
- **Resolution.** The lookup asks the CRM for up to 11 matches: one
  resolves, more than one is `ambiguous` with up to 10 candidates
  (`contact_id`, `name`, `email`, `phone`) and a truncation flag. A
  `contact_id` is resolved only by `get_contact`.
- **Refusals before writes.** `create_invoice` and `create_service` return
  before their repository call, so a refused request writes nothing.
- `mechanism: one resolution function with a closed set of outcomes, used
  by every customer-resolving tool; balances on the single facts owner |
  strongest available at this owner | justified`.
- `restriction: an ambiguous phone or email is refused on create_invoice
  and create_service | kept (contract C1; guessing bills the wrong account,
  and the cost is one more call with contact_id). An unknown contact_id is
  refused on create_invoice | kept (contract C2; dropping it would create
  an invoice with no customer link while reporting success).`

## Intentional

- **`customer_balance.outstanding_balance` is redefined** as the sum of
  `amount_owed` (contract Intentional). An overpaid invoice's credit is no
  longer subtracted.
- **A malformed `contact_id` is `customer_not_found`,** like a UUID that
  names no contact. Before, it was silently replaced by the phone or email
  match, which could bind to a different customer than the caller named.
- **`create_invoice` with an unknown `contact_id` is now refused.** Before,
  the invoice was created without a contact. A phone or email that matches
  nobody still creates the invoice with no contact, as before.
- **The read tools' not-found payload is unchanged.** `create_service`'s
  keeps its text and gains `error_code: customer_not_found`.
- **Candidates carry name, email and phone.** The caller is already
  authorized to read customer records, and needs them to choose.

## Deferred

- Slice 3: routing descriptions and server instructions (D2, D3), the
  shared-registration test, the eval case and the docs. The read-only
  server's `customer_balance` and `payment_history` wrappers become shared
  registrations there.
- Linking or merging the duplicate contacts is an operator data decision.
- Parked hardening: none.

## Verification

- pytest with `ATLAS_RECEIVABLES_TEST_DATABASE_URL` on a throwaway cluster
  (127.0.0.1:55439), over the read-model, outage, read-only, draft-writer,
  shared-pool, restore, approve-and-send, line-item, monthly-generation,
  repository, eval-harness, connector-check and doc-audit test files.
- The mutation runs listed in the Review Contract.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/mcp/invoicing_server.py` | 149 |
| `atlas_brain/storage/repositories/invoice.py` | 66 |
| `plans/PR-Invoicing-MCP-Customer-Resolution.md` | 191 |
| `tests/test_invoicing_mcp_outage_reporting.py` | 9 |
| `tests/test_invoicing_mcp_read_model.py` | 206 |
| **Total** | **621** |
