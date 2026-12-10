# PR-Invoicing-MCP-Tool-Text

## Why this slice exists

Implements the contract amendment
`plans/PR-Invoicing-MCP-Tool-Text-Contract.md` (#2584, accepted
2026-12-08): D4 (a published text names only tools its server publishes)
and D5 (the service dates say what they mean), criteria 17 and 18.

It also implements amendment A1
(`plans/PR-Invoicing-MCP-Tool-Text-Contract-A1.md`, #2586). The
implementation's scan found a D4 break that the contract's scan missed,
because it sits in a schema description, not a tool description. A1
widens the texts D4 covers; D4's rule is unchanged.

The diff is over the 400-line soft cap. Code and tests are about 320
lines; the rest is this plan. Splitting them would leave a PR whose plan
describes code it does not contain.

### Problem-derived contract

Checked against main 4d79d1b6d.

- Root causes:
  1. `list_pending_drafts`' description names `approve_and_send`. D1
     publishes it on the read-only and draft-writer servers, and neither
     registers that tool.
  2. `InvoiceLineItemInput`'s class docstring
     (`atlas_brain/mcp/invoicing_server.py:119`) names `create_invoice`
     and `update_invoice`. Pydantic publishes it under `$defs` in the
     input schemas of the draft writer's `create_draft_invoice` and
     `update_draft_invoice` (A1).
  3. Nothing compares what a server publishes with its tool list.
  4. `list_services` and `get_service` say nothing about
     `last_invoiced_at` and `next_invoice_date`. Their only writer is
     `mark_invoiced` (`atlas_brain/storage/repositories/customer_service.py:259`),
     called once per service of a created invoice
     (`atlas_brain/autonomous/tasks/monthly_invoice_generation.py:533-542`).
  5. No test pins what a skipped month leaves on those dates. The
     real-database harness covers the billed case only
     (`tests/test_legacy_monthly_autoinvoice_writer_harness.py:568-572`).
- The correct fix must touch the two docstrings that name absent tools,
  the `list_services` and `get_service` docstrings, a test over everything
  each server publishes, and a run test that reads the dates the real
  repository persists after each skip.
- Must not change: any tool's name, parameters or result, the tool sets,
  the monthly run, or the date writer.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 4

1. `atlas_brain/mcp/invoicing_server.py`: the `list_pending_drafts` and
   `InvoiceLineItemInput` docstrings without the absent tools' names (D4);
   the `list_services` and `get_service` docstrings (D5).
2. `tests/test_invoicing_mcp_read_model.py`: criterion 17; the D5 phrases.
3. `tests/test_legacy_monthly_autoinvoice_writer_harness.py`: criterion
   18, on the real repositories in the armed real-database harness.
4. This plan.

### Review Contract

- Acceptance criteria (contract numbering):
  - **17, D4 with A1.** `test_published_text_names_only_its_own_tools`
    (`tests/test_invoicing_mcp_read_model.py:1207`).
    - It reads each server through FastMCP's `list_tools`, `list_prompts`,
      `list_resources` and `list_resource_templates`, plus the
      instructions.
    - Every string in each listed object, keys and values, is split into
      whole identifiers.
    - The names checked are the three servers' registered tools, derived
      at test time. Each one found must be registered on the server that
      published it.
    - Positive control inside the test: on the write and read-only
      servers, the scan sees `receivables_summary` name
      `list_pending_drafts`.
    - Near-miss control, through the same scan and filter: on the
      read-only server, a bare `approve_and_send` is a violation, and
      `approve_and_send_extra` and `reapprove_and_send` are not mentions.
  - **18, the text.** `D2_PHRASES` gains `last_invoiced_at`,
    `next_invoice_date` and "first day of the current month" for
    `list_services`, and "list_services" for `get_service`. Criterion 14
    checks them on both servers that publish the two tools.
  - **18, the truth.** `test_skipped_month_leaves_service_dates_unchanged`
    (`tests/test_legacy_monthly_autoinvoice_writer_harness.py:767`), on
    the real `CustomerServiceRepository` and `InvoiceRepository`. Every
    service starts with March recorded (03-31, 04-01).
    - Three skip paths, each in its own disposable schema: a Per Visit
      service with no events, a customer invoiced for the month another
      way, and an invoice that fails to create. Each run has a billed
      control whose persisted dates move to 04-30 and 05-01. The skipped
      service's persisted dates stay at March, and the run's result
      reports that skip and no other.
    - The unrecorded path: the date update fails after create, and the
      run still reports the invoice. A rerun skips it and the dates stay
      at March. A control then makes the same update, which succeeds.
- Mutation runs, each applied, run, and restored with a hash check:

  | Mutant | Result |
  |---|---|
  | N1: the old `list_pending_drafts` text | 17 fails on read-only and draft writer, not write |
  | N2: the old `InvoiceLineItemInput` docstring | 17 fails on draft writer only (4 mentions) |
  | N3: "first day of the current month" removed | 14 fails |
  | N4: tool names matched as substrings | 17 fails (the near-miss control) |
  | M1: no-events skip removed | 18 fails |
  | M2: cross-pipeline skip removed | 18 fails |
  | M3: create-failure skip removed | 18 fails |
  | M4: rerun `source_ref` skip removed | 18 fails |
  | M5: a failed date update propagates | 18 fails |
  | M6: the recorded next date dropped | 18 fails |

  N3 removes both copies of the phrase. With one copy left, it survives,
  because the check is that the phrase is present, which still holds.
  M2 and M4 fail on the reported skips, not on the dates: with the skip
  assertions removed, both pass. Without the pre-check, migration 385's
  unique index refuses the duplicate invoice, and the create-failure skip
  keeps the dates. Without the `source_ref` skip, the cross-pipeline
  pre-check meets the run's own April invoice.
- Reachability: both criteria read the servers as a client lists them.
- Affected surfaces:
  - the `list_pending_drafts` description, on all three servers;
  - the `list_services` and `get_service` descriptions, on the write and
    read-only servers;
  - the line-item schema description, in `create_invoice` and
    `update_invoice` (write) and in `create_draft_invoice` and
    `update_draft_invoice` (draft writer).
- Risk areas: a client that cached the old descriptions keeps them until
  it reconnects.
- Reviewer rules triggered: R1, R2, R5 (`atlas_brain/mcp/**`), R3
  (invoicing).

### Deployed-config probing

N/A: no config key changes. Units 8060, 8065 and 8072 and the draft-writer
unit publish the new text after an operator-approved restart.

### Files touched

- `atlas_brain/mcp/invoicing_server.py`
- `plans/PR-Invoicing-MCP-Tool-Text.md`
- `tests/test_invoicing_mcp_read_model.py`
- `tests/test_legacy_monthly_autoinvoice_writer_harness.py`

## Mechanism

- **Docstrings.** Text only. `list_services` and `get_service` stay
  function docstrings, because D1's `add_tool` publishes the function's own.
- **Criterion 17.** FastMCP's listing, dumped with `model_dump`, is walked
  as data. Only the leaf strings are split, with `[A-Za-z_][A-Za-z0-9_]*`.
  Those strings are prose, and no parser exists for prose. An identifier
  is a lexical, bounded token, and the maximal match is what makes a name
  inside a longer identifier not a mention.
- **Criterion 18's harness.** The armed real-database harness binds the
  real repositories to a disposable schema, as its billed-case test does.
  Each skip path gets its own schema, so one path's invoices and dates
  cannot reach another's run. The failures are the database's own: a
  trigger refuses the write (an invoice insert, or the date update), and
  the real repository raises as it would on a real failure. Only the
  calendar, the CRM, PDF rendering and email are stubbed, the outer
  boundary the billed-case test stubs too.
- `mechanism: FastMCP's listing walked structurally, an identifier
  tokenizer only over its prose leaves | strongest available at this owner
  | justified`.
- `restriction: D4's rule, kept with the need the contract's restriction
  review gives (a model calls a tool that does not exist); A1 widens the
  texts it covers, not the rule. D5 adds none.`

## Intentional

- **The no-events case gives the Per Visit service a billed sibling.**
  Alone, its empty bundle is dropped by the empty-line-items check
  (`monthly_invoice_generation.py:347`), and removing the no-events skip
  would survive. It is also the case D5 is about: the customer was
  invoiced, yet that service's dates do not move.
- **Criterion 18 is asserted on persisted dates, not on calls.** The
  contract words its evidence as "never passed to `mark_invoiced`".
  AGENTS.md §3e.1 forbids asserting a fake's call arguments, so the test
  asserts the effect: the row's dates stay at March. `mark_invoiced` is
  the dates' only writer, and an April run would write April dates, so
  the two say the same thing. The behavior D5 describes is unchanged.
- **Criterion 18 is in the real-database harness**, which already proves
  the billed case there, and runs armed in CI ("Legacy monthly writer
  harness"). The faked cross-pipeline dedup harness is left as it is on
  main.
- **A1 merged before this code.** It changed the accepted contract after
  acceptance, so it went through its own PR (#2586) first. D4's rule and
  reason are unchanged.

## Deferred

- From the contract: a view of unbilled work (a product decision), and the
  date writer's fixes (unconditional overwrite; a failed update never
  repaired).
- The restart of the four units, and a connector refresh where a client
  caches descriptions: operator steps.
- Parked hardening: none.

## Verification

- pytest with `ATLAS_RECEIVABLES_TEST_DATABASE_URL` on a throwaway cluster
  (127.0.0.1:55439): the read-model, run-harness, read-only, draft-writer,
  line-item, approve-and-send selection, CLAUDE.md-claims and legacy opt-in
  test files. `tests/test_monthly_invoice_generation.py` is left out: it
  calls `init_database()` against the configured database.
- The writer harness, armed, on a second throwaway cluster at the only
  target it admits (127.0.0.1:5432, `atlas_receivables_test`). Unarmed,
  the new test skips with the harness's other database tests. No
  harness schema is left behind.
- The mutation runs above.
- `scripts/audit_claude_md_claims.py` and
  `scripts/audit_mcp_tool_names_match_docs.py`.
- A private-data scan of the diff found no customer names, invoice numbers
  or amounts.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/mcp/invoicing_server.py` | 37 |
| `plans/PR-Invoicing-MCP-Tool-Text.md` | 225 |
| `tests/test_invoicing_mcp_read_model.py` | 94 |
| `tests/test_legacy_monthly_autoinvoice_writer_harness.py` | 189 |
| **Total** | **545** |
