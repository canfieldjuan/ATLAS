# PR-Invoicing-MCP-Read-Tool-Routing

## Why this slice exists

Slice 3 of 3 of the accepted contract
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575). Slices 1 and 2
made the read tools answer honestly and added `receivables_summary`. This
slice makes a small model reach the right tool: one registration per shared
tool (D1), descriptions that route (D2), the routing rule in the server
instructions (D3), and the local-model eval case that shows it end to end
(criterion 15).

### Problem-derived contract

- Root cause (contract root cause 6):
  - the read-only server still wraps four of the write server's read tools
    (`customer_balance`, `payment_history`, `list_services`, `get_service`)
    with its own one-line docstrings, so the connector a small model uses
    sees a different and thinner description than the write server
    publishes, and the two can drift;
  - nothing at the server level tells a model that "what is owed" has one
    tool, so it adds up invoice lists;
  - the eval harness has no case for that question;
  - the eval harness passes its tool-call timeout to the MCP client as a
    float. The client takes a `timedelta`, so every live tool call raises
    `AttributeError` inside the SDK. Introduced with the harness in #1933;
    its test used a fake session that accepts anything.
- The correct fix must touch:
  - the read-only server's four wrappers, replaced by registrations of the
    write server's functions;
  - the descriptions of the tools that lacked a routing sentence;
  - both servers' `instructions`;
  - `scripts/eval_local_mcp_models.py`: the new case, and the timeout at
    the one place the harness calls the client.
- Must not change: any tool's name, parameters or result, the tool sets,
  and the draft-writer server.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 9

1. `atlas_brain/mcp/invoicing_readonly_server.py`: nine `mcp.add_tool`
   registrations and no wrapper; the instructions gain the routing rule.
2. `atlas_brain/mcp/invoicing_server.py`: `RECEIVABLES_ROUTING_RULE`, used
   by both servers' instructions; routing sentences on `customer_balance`,
   `payment_history`, `list_services` and `get_service`.
3. `scripts/eval_local_mcp_models.py`: the `receivables_owed` case; the
   tool-call timeout as a `timedelta`.
4. Tests and docs: criteria 13 and 14 in
   `tests/test_invoicing_mcp_read_model.py`; the harness tests; the
   read-only D1 test covers all nine tools; the eval runbook and
   `CLAUDE.md`.

### Review Contract

- Acceptance criteria (contract numbering):
  - **13, one registration.** For every tool name the write and read-only
    servers share, the function object, the input schema and the
    description are identical; the same for the draft writer's two shared
    tools. The shared names are derived at test time. Settled by
    `test_shared_read_tools_have_one_registration`.
  - **14, routing text.** Each D2 phrase is in its tool's published
    description on both servers, the nine read tools each have an entry,
    and the D3 rule is in both servers' instructions. Settled by
    `test_read_tool_descriptions_route`.
  - **15, small model.** `receivables_owed` is a default invoicing case
    expecting `receivables_summary` with result grounding (settled by
    `test_main_lists_cases_without_requiring_model`). The run with
    Qwen3.5-9B on a throwaway database seeded with the criterion 7 ledger
    is evidence attached to the PR, not a CI test.
  - **16, connector smokes.** Already settled in #2581; the tool sets do
    not change here.
  - **Harness timeout.** `_call_mcp_tool` completes a call through the
    installed MCP client. Settled by
    `test_call_mcp_tool_runs_against_the_installed_mcp_client`, which uses a
    real in-memory client session, and fails on the float.
- Mutation runs, each applied, run and restored: a read-only wrapper put
  back; a description changed on one server only; the rule dropped from
  one server's instructions; a D2 phrase removed; the timeout as a float.
- Reachability: criteria 13 and 14 read the tools as published by each
  server's tool manager, which is what `list_tools` returns to a client.
- Affected surfaces: the descriptions of four read tools on the write
  server, and the descriptions and input-schema titles of the same four on
  the read-only servers; both servers' instructions.
- Risk areas: a connector that cached the old descriptions needs a
  refresh.
- Reviewer rules triggered: R1, R2, R5 (`atlas_brain/mcp/**`), R8.

### Deployed-config probing

N/A: no config key changes. Units 8060, 8065 and 8072 pick this up, with
slice 2, on an operator-approved cutover and restart.

### Files touched

- `CLAUDE.md`
- `atlas_brain/mcp/invoicing_readonly_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `docs/local_mcp_model_eval_runbook.md`
- `plans/PR-Invoicing-MCP-Read-Tool-Routing.md`
- `scripts/eval_local_mcp_models.py`
- `tests/test_eval_local_mcp_models.py`
- `tests/test_invoicing_mcp_read_model.py`
- `tests/test_invoicing_readonly_mcp.py`

## Mechanism

- **D1.** `mcp.add_tool(_full.<tool>)` registers the write server's
  function itself, so the schema and description cannot differ. The
  registrations stay as nine explicit lines because the doc audits count
  them statically.
- **D2.** `receivables_summary`, the two list tools, `get_invoice` and
  `list_pending_drafts` already carried their phrases from slices 1 and 2.
  This PR adds a routing sentence to the other four.
- **D3.** One constant holds the rule with the tool named ("call
  receivables_summary first"), because "call this first" only reads
  correctly inside that tool's own description.
- **Harness.** `timedelta(seconds=timeout)` at the single call site.
- `mechanism: one function object registered on both servers; one constant
  for the rule | strongest available at this owner | justified`.
- `restriction: none added or kept by this PR`.

## Intentional

- **The read-only server's four tool descriptions get longer**, and
  `customer_balance` there now documents `ambiguous_customer`. That is the
  point of D1.
- **The D3 rule names the tool** where the D2 phrase says "this".
- **The harness fix rides here** because criterion 15 cannot be run
  without it, and it is one line at the call site.

## Deferred

- The deploy of slices 2 and 3 together, and the connector refresh, are
  operator steps.
- Parked hardening: none.

## Verification

- pytest with `ATLAS_RECEIVABLES_TEST_DATABASE_URL` on a throwaway cluster
  (127.0.0.1:55439) over the invoicing MCP, read-model, outage, read-only,
  draft-writer, shared-pool, eval-harness, connector-check and doc-audit
  test files.
- `python scripts/audit_claude_md_claims.py` and
  `python scripts/audit_mcp_tool_names_match_docs.py`.
- The mutation runs listed in the Review Contract.
- The eval run described under criterion 15.

## Estimated diff size

| File | LOC |
|---|---:|
| `CLAUDE.md` | 5 |
| `atlas_brain/mcp/invoicing_readonly_server.py` | 49 |
| `atlas_brain/mcp/invoicing_server.py` | 30 |
| `docs/local_mcp_model_eval_runbook.md` | 16 |
| `plans/PR-Invoicing-MCP-Read-Tool-Routing.md` | 164 |
| `scripts/eval_local_mcp_models.py` | 14 |
| `tests/test_eval_local_mcp_models.py` | 29 |
| `tests/test_invoicing_mcp_read_model.py` | 66 |
| `tests/test_invoicing_readonly_mcp.py` | 2 |
| **Total** | **375** |
