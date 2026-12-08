# PR-Invoicing-MCP-Receivables-Summary

## Why this slice exists

Slice 2, part A of 2, of the accepted contract
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575, accepted by the
operator on 2026-12-07; "Yes start" for slice 2 on 2026-12-08). Slice 1
(#2576, #2579, #2580) gave the derived invoice facts one owner and put the
lists on it. This part adds `receivables_summary` (contract S1 to S5). Part B
moves `customer_balance` and `payment_history` onto the same owner (S6) and
makes customer resolution refuse to guess (C1, C2).

Slice 2 is split for size: the summary is one concern (a new read tool), and
the resolution change touches the write tools.

### Problem-derived contract

- Root cause (contract root cause 1): no tool answers "who owes what". A
  model has to enumerate invoices and add them up itself, and it cannot tell
  when a list was cut short.
- The correct fix must touch:
  - one repository read that sums every open receivable in SQL NUMERIC, on
    the derived-facts owner, with totals and the page in one snapshot;
  - one tool on the write and read-only servers, with a typed `limit`, the
    shared admission and an opaque cursor;
  - the retry-class table, and everything that pins the servers' tool sets
    (the connector checks, the eval preset, the docs and their audits),
    because a tool the read-only server publishes must be in each of them.
- Must not change: every existing tool's behavior, the stored data, and the
  outage contract.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 15

1. `atlas_brain/storage/repositories/invoice.py`: `receivables_summary`
   and `ReceivablesSummary`. An open receivable is an invoice whose derived
   `amount_owed` is above zero and that is not a test fixture.
2. `atlas_brain/mcp/invoicing_server.py`: the `receivables_summary` tool,
   `SummaryLimit` (1 to 200), `_summary_cursor_position`, and the tool's
   `read` entry in `TOOL_RETRY_CLASSES`.
3. `atlas_brain/mcp/invoicing_readonly_server.py`: registers the write
   server's function with `add_tool` (D1).
4. Tool-set pins that must name the new tool:
   - `scripts/check_invoicing_readonly_mcp_connector.py` and
     `scripts/check_invoicing_readonly_oauth_e2e.py` (expected);
   - `scripts/check_invoicing_draft_writer_mcp_connector.py` (denied);
   - `scripts/eval_local_mcp_models.py` (the read-only preset);
   - `CLAUDE.md` and `docs/MCP_CHATGPT_OAUTH_ROLLOUT_RUNBOOK.md`.
5. Tests: `tests/test_invoicing_mcp_read_model.py` (the criteria below),
   `tests/test_invoicing_mcp_outage_reporting.py`,
   `tests/test_invoicing_readonly_mcp.py`,
   `tests/test_check_invoicing_readonly_mcp_connector.py` and
   `tests/test_audit_claude_md_claims.py` (tool sets and counts).

### Review Contract

- Acceptance criteria (contract numbering):
  - **7, summary invariants.** A seeded ledger has six customers that owe:
    one with two billed names, two tied on the amount owed, and two with no
    contact. It also has a draft, a void, a paid invoice, an open invoice
    paid in full, a test fixture and an invoice with a status outside the
    vocabulary; none of those is a receivable.
    - An independent Python oracle in the test gives the totals, the aging
      and every customer row (S2), in order (S4).
    - On the write and read-only servers, walking all pages at limits 1, 2
      and 50 returns exactly the oracle's rows, and every page carries the
      same totals.
    - Every S3 invariant holds in exact decimal arithmetic.
    - The unknown-status invoice is named in `warnings`.
    - An empty ledger answers zero totals and no rows.
    - Settled by `test_receivables_summary_invariants`.
  - **9, aging buckets.** Invoices due 0, 1, 30, 31, 60, 61, 90 and 91 days
    ago, with power-of-two amounts, land in the named buckets. Settled by
    `test_summary_aging_bucket_boundaries`.
  - **12, outage.** With the pool uninitialized, `receivables_summary`
    returns the E1 payload on both servers, and it is classed `read`. Settled
    by `test_invoicing_tools_report_database_unavailable`,
    `test_readonly_tools_report_database_unavailable` and
    `test_every_invoicing_tool_declares_a_retry_class`.
  - **Snapshot (S3).** A write committed between the totals and the page
    does not appear in either. Settled by
    `test_summary_totals_and_page_share_one_snapshot`.
  - **Guard class closure.**
    - `test_argument_admission_closes_the_class` now generates the summary's
      `limit` (1 to 200) on every server that publishes it.
    - `test_summary_cursor_admission_closes_the_class` generates key values
      x cursor families (this tool, the invoice kind, another query) x
      containers against an oracle from S4.
    - `test_summary_refuses_a_foreign_cursor` passes an invoice-list cursor
      and out-of-range limits through `mcp.call_tool`.
  - **Mutation runs.** Twenty mutants, each applied, run and restored, each
    failing a test:
    - test rows counted; zero-owed rows counted;
    - three aging boundaries (30/31, 90/91, current including day 1);
    - grouped by name only; no-contact customers merged;
    - the keyset dropping ties; the oldest name shown;
    - no snapshot; `has_more` off by one; `total_matching` as the page;
    - the unknown count not reported;
    - partial counting unpaid; overdue counting everything;
    - the limit admitting booleans;
    - the cursor's kind, amount and contact each unchecked;
    - the outage answered as an internal error.
- Reachability: every summary test goes through `mcp.call_tool`, on the
  write and read-only servers for criterion 7.
- Affected surfaces: one new read tool on the write (8060) and read-only
  (8065, 8072) servers.
- Risk areas:
  - a total that silently leaves out or double counts a receivable;
  - a page walk that skips or repeats a customer;
  - a tool set the connector checks no longer match.
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/mcp/**`), R8
  (snapshot), R10, R12 (connector checks and docs), R14 (admission).

### Deployed-config probing

N/A: no config key changes. Units 8060, 8065 and 8072 pick this up on an
operator-approved cutover and restart. The read-only connector then publishes
nine tools, so the claude.ai / ChatGPT connector needs a refresh (operator
step).

### Files touched

- `CLAUDE.md`
- `atlas_brain/mcp/invoicing_readonly_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/storage/repositories/invoice.py`
- `docs/MCP_CHATGPT_OAUTH_ROLLOUT_RUNBOOK.md`
- `plans/PR-Invoicing-MCP-Receivables-Summary.md`
- `scripts/check_invoicing_draft_writer_mcp_connector.py`
- `scripts/check_invoicing_readonly_mcp_connector.py`
- `scripts/check_invoicing_readonly_oauth_e2e.py`
- `scripts/eval_local_mcp_models.py`
- `tests/test_audit_claude_md_claims.py`
- `tests/test_check_invoicing_readonly_mcp_connector.py`
- `tests/test_invoicing_mcp_outage_reporting.py`
- `tests/test_invoicing_mcp_read_model.py`
- `tests/test_invoicing_readonly_mcp.py`

## Mechanism

- **One CTE on the derived-facts owner.** `open_receivables` selects
  invoices through `_derived_facts_sql()` where `amount_owed > 0` and the row
  is not a test fixture. `customers` groups them by contact, or by exact
  customer name when there is no contact.
- **One snapshot.** The totals, the unknown-status count and the page are
  read in one `REPEATABLE READ, READ ONLY` transaction and summed in SQL
  NUMERIC.
- **Keyset paging.** Customers sort by amount owed (descending), then
  contact, then name, compared in the `C` collation in both the order and
  the cursor predicate. The cursor carries that key and is bound to its
  kind.
- `mechanism: typed limit enforced by FastMCP plus the shared admission;
  one cursor admission function; SQL aggregation on the single facts owner |
  strongest available at this owner | justified`.
- `restriction: at most 200 customers a page | kept (contract S4;
  has_more loses nothing). Test fixtures and unknown statuses excluded with
  no opt-in | kept (contract S3; a fixture is never a receivable, and the
  unknown count is reported in warnings).`

## Intentional

- **No filters.** The contract gives the summary no customer or context
  filter; `customer_balance` answers for one customer.
- **The tool-set pins change in this PR,** not in slice 3. The connector
  checks compare exact tool sets, so they would fail against a server that
  publishes the new tool.
- **The eval preset gains the tool name only.** The `receivables_owed` eval
  case (criterion 15) stays in slice 3.
- **`aging.current` equals `total_current`.** They are one SQL sum, reported
  under both contract keys.

## Deferred

- Slice 2, part B: `customer_balance` and `payment_history` on the same
  owner (S6, criterion 8), and customer resolution (C1, C2, criteria 10 and
  11).
- Slice 3: routing descriptions and server instructions (D2, D3), the
  shared-registration test, the eval case and the remaining docs.
- Parked hardening: none.

## Verification

- pytest with `ATLAS_RECEIVABLES_TEST_DATABASE_URL` on a throwaway cluster
  (127.0.0.1:55439), over the read-model, outage, read-only, draft-writer,
  shared-pool, restore, approve-and-send, line-item, monthly-generation,
  repository, eval-harness, connector-check and doc-audit test files.
- `python scripts/audit_claude_md_claims.py` and
  `python scripts/audit_mcp_tool_names_match_docs.py`.
- The mutation runs listed in the Review Contract.

## Estimated diff size

| File | LOC |
|---|---:|
| `CLAUDE.md` | 20 |
| `atlas_brain/mcp/invoicing_readonly_server.py` | 1 |
| `atlas_brain/mcp/invoicing_server.py` | 91 |
| `atlas_brain/storage/repositories/invoice.py` | 169 |
| `docs/MCP_CHATGPT_OAUTH_ROLLOUT_RUNBOOK.md` | 2 |
| `plans/PR-Invoicing-MCP-Receivables-Summary.md` | 198 |
| `scripts/check_invoicing_draft_writer_mcp_connector.py` | 1 |
| `scripts/check_invoicing_readonly_mcp_connector.py` | 1 |
| `scripts/check_invoicing_readonly_oauth_e2e.py` | 1 |
| `scripts/eval_local_mcp_models.py` | 1 |
| `tests/test_audit_claude_md_claims.py` | 2 |
| `tests/test_check_invoicing_readonly_mcp_connector.py` | 2 |
| `tests/test_invoicing_mcp_outage_reporting.py` | 7 |
| `tests/test_invoicing_mcp_read_model.py` | 292 |
| `tests/test_invoicing_readonly_mcp.py` | 1 |
| **Total** | **789** |
