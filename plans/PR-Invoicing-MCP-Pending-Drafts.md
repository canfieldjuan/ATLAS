# PR-Invoicing-MCP-Pending-Drafts

## Why this slice exists

Slice 1, part 3 of 3, of the accepted contract
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575, accepted by the
operator on 2026-12-07):
- part 1 (`plans/PR-Invoicing-MCP-Derived-Facts.md`) gave the derived facts
  one owner;
- part 2 (`plans/PR-Invoicing-MCP-Paged-Invoice-Lists.md`) paged the invoice lists
  on it;
- this part does the same for `list_pending_drafts`.

The contract says `list_pending_drafts`:
- keeps its row shape and adds `is_test`;
- moves its `business_context_id` filter into SQL;
- adds `total_matching` and `has_more`;
- still shows every draft `approve_and_send` would mail, test or not.

### Problem-derived contract

- Root cause (contract root causes 2 and 5, in the drafts tool):
  - The context filter runs in Python after the SQL limit, so matching
    drafts past the cap are dropped silently.
  - The response has no match count and no sign of truncation.
  - A malformed `contact_id` is dropped, so the tool shows every customer's
    drafts as if they were that customer's.
  - Nothing marks a test draft.
- The correct fix must touch:
  - a repository read that applies every filter in SQL and carries
    `is_test` from the derived-facts owner;
  - typed parameters with the shared admission;
  - totals computed over every matching draft;
  - one registration on the read-only and draft-writer servers.
- Must not change: the annotation rules (`_annotate_draft` blockers and
  warnings), which drafts `approve_and_send` sends, and the stored data.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 10

1. `atlas_brain/storage/repositories/invoice.py`: `list_draft_invoices`
   returns every draft matching `contact_id` and `business_context_id`,
   newest first, test drafts included, each with `is_test`, in one
   statement.
2. `atlas_brain/mcp/invoicing_server.py`:
   - `DraftListLimit` (1 to 200, refusing JSON true/false through part 2's
     `_refuse_boolean`);
   - `list_pending_drafts` takes a typed `contact_id: UUID`, uses
     `_admit_arguments` and `_unknown_contact_json`, annotates every
     matching draft, and applies `only_blocked`;
   - `summary` and `total_matching` count every matching draft; `drafts`
     holds the first `limit`; `has_more` and `returned` say so;
   - `_annotate_draft` adds `is_test` from the repository row.
3. `atlas_brain/mcp/invoicing_readonly_server.py` and
   `atlas_brain/mcp/invoicing_draft_writer_server.py`: the write server's
   `list_pending_drafts` (and, on the draft writer, `get_invoice`) are
   registered with `add_tool` instead of wrapped.
4. Tests:
   - `tests/test_invoicing_mcp_read_model.py` gains the drafts criteria;
   - `tests/test_invoicing_readonly_mcp.py` and
     `tests/test_invoicing_draft_writer_mcp.py`: single-registration
     checks;
   - `tests/test_monthly_invoice_generation.py`: the annotation fixtures
     carry `is_test`, and the fake repository answers
     `list_draft_invoices`.

### Review Contract

- Acceptance criteria (contract numbering):
  - **6, drafts half.**
    - A test draft is hidden from `list_invoices` but listed by
      `list_pending_drafts` with `is_test: true`, on the write and read-only
      servers.
    - `returned == total_matching == 2` and `has_more` is false.
    - Settled by `test_test_rows_hidden_from_lists_but_not_from_drafts`.
  - **Honest totals.** With 5 drafts and `limit` 2, the response returns 2,
    with `total_matching` 5, `has_more: true`, and summary total 5.
    - A `business_context_id` or `contact_id` filter returns exactly the
      matching drafts.
    - `only_blocked` with `limit` 1 reports all 5 blocked drafts as
      matching.
    - Settled by `test_pending_drafts_report_more_than_the_page`.
  - **5, drafts entries.**
    - Through `mcp.call_tool` on both servers, a malformed `contact_id` and
      `limit` 0 and 201 are validation errors. Settled by
      `test_read_tool_schemas_reject_unanswerable_input`.
    - An unknown `contact_id` answers `customer_not_found`, and a direct
      call with a bad `contact_id` or `limit` answers `invalid_argument`.
      Settled by `test_read_tools_answer_bad_cursor_and_unknown_customer`.
  - **D1, these tools.** The read-only server's `list_pending_drafts` and
    the draft writer's `get_invoice` and `list_pending_drafts` are the write
    server's functions. Settled by
    `test_invoicing_readonly_mcp_publishes_full_server_invoice_read_tools`
    and `test_invoicing_draft_writer_publishes_full_server_read_tools`.
  - **Guard class closure.** Part 2's
    `test_argument_admission_closes_the_class` now also generates the drafts
    family (`contact_id`, a 1 to 200 `limit` grammar, `only_blocked`), on
    every server that publishes the tool, write, read-only and draft writer.
    Removing the boolean refusal from `DraftListLimit` fails it.
  - **Mutation runs.** Each mutant fails its test:
    - test drafts hidden;
    - `total_matching` set to the page;
    - `has_more` false;
    - the context filter ignored;
    - the contact filter ignored;
    - the summary counted over the page;
    - the unknown-contact check skipped;
    - admission skipped;
    - the draft limit admitting booleans.
- Reachability: every drafts test goes through `mcp.call_tool`, on both
  servers for criterion 6.
- Affected surfaces: the `list_pending_drafts` response and schema on all
  three servers, and the draft writer's `get_invoice` registration.
- Risk areas:
  - a draft that `approve_and_send` would mail missing from the review list;
  - a truncated list that reads as complete;
  - a customer filter that silently widens.
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/mcp/**`), R8, R14
  (admission).

### Deployed-config probing

N/A: no config key changes. Units 8060, 8065 and 8072 and the draft writer
pick this up on an operator-approved cutover and restart.

### Files touched

- `atlas_brain/mcp/invoicing_draft_writer_server.py`
- `atlas_brain/mcp/invoicing_readonly_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/storage/repositories/invoice.py`
- `plans/PR-Invoicing-MCP-Pending-Drafts.md`
- `tests/test_invoicing_draft_writer_mcp.py`
- `tests/test_invoicing_mcp_read_model.py`
- `tests/test_invoicing_readonly_mcp.py`
- `tests/test_monthly_invoice_generation.py`

## Mechanism

- **One statement.** `list_draft_invoices` reuses `_query_conditions` with
  `status: draft` and `include_test: True`, so the drafts read and the
  invoice lists share one filter owner and one `is_test`. One statement is
  one snapshot.
- **All matching drafts are annotated in Python,** with the unchanged
  `_annotate_draft`, the same rules `approve_and_send` applies. Then
  `only_blocked` is applied, and the totals cover what matched.
- **A count is not taken in SQL.** `only_blocked` depends on blockers that
  only `_annotate_draft` decides. A SQL copy of those rules would be a
  second owner.
- `mechanism: typed signature enforced by FastMCP plus the shared
  admission; SQL filters through the one filter owner | strongest available
  | justified`.
- `restriction: limit at most 200 (the existing cap, now published in the
  schema instead of applied silently) | kept`.

## Intentional

- **The response gains `returned`, `total_matching`, `has_more`,** and
  `is_test` on each draft. `summary` now covers every matching draft, not
  only the returned ones. Before, the two were the same set, because
  nothing past the cap was reported.
- **Every matching draft is read to count them.** The draft queue is the
  operator's review queue, and `approve_and_send` processes it in full.
- **`contact_id` is typed on this tool too.** The contract's root cause 5
  (a malformed id widens the list) applies to it as much as to the invoice
  lists.

## Deferred

- Slices 2 and 3 of the contract: `receivables_summary`, the balances,
  customer resolution, routing descriptions, connector smokes, the eval
  case, and the docs.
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

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/mcp/invoicing_draft_writer_server.py` | 25 |
| `atlas_brain/mcp/invoicing_readonly_server.py` | 17 |
| `atlas_brain/mcp/invoicing_server.py` | 60 |
| `atlas_brain/storage/repositories/invoice.py` | 46 |
| `plans/PR-Invoicing-MCP-Pending-Drafts.md` | 208 |
| `tests/test_invoicing_draft_writer_mcp.py` | 6 |
| `tests/test_invoicing_mcp_read_model.py` | 87 |
| `tests/test_invoicing_readonly_mcp.py` | 2 |
| `tests/test_monthly_invoice_generation.py` | 11 |
| **Total** | **462** |
