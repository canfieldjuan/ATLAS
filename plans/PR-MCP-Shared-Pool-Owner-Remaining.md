# PR-MCP-Shared-Pool-Owner-Remaining

## Why this slice exists

Completes Slice A of the accepted contract
`plans/PR-MCP-Shared-Database-Lifecycle.md` (#2569). A1
(`plans/PR-MCP-Shared-Pool-Owner.md`, #2570, merged ae846a470) added the process-level pool
owner and moved the three invoicing servers to it. Ten other MCP servers
still open and close the global pool in their per-session FastMCP lifespan,
so any of their sessions ending closes the pool under the others. This PR
moves them to the owner and closes the class structurally, so the per-session
close cannot come back.

### Problem-derived contract

- Root cause: the same as A1. In mcp SDK 1.26.0 a FastMCP `lifespan` runs
  once per client session over streamable HTTP and SSE, and these servers
  initialize and close the global pool in it.
- Correct fix must touch/change: every remaining pool-using server's lifespan
  and entry points; the shared SSE runner; an AST scan proving no module
  other than the owner opens or closes the pool; an AST scan proving every
  pool-using server's entry points run through the owner.
- Must not change: tool names, schemas and results; the CRM server's
  tolerance of a failed migration 350; the memory server's warn-only Graphiti
  check; the auth middleware; the Twilio server, which has no database.

## Scope (this PR)

Ownership lane: mcp/shared-db-lifecycle
Slice phase: Production hardening

1. `atlas_brain/mcp/auth.py`: `sse_uvicorn_config(mcp, host, port)` builds
   the secured SSE app's uvicorn config. `run_sse_with_auth` keeps serving the
   no-database Twilio server through it.
2. The b2b, calendar, email, intelligence and scraper servers: the lifespan
   comes from the owner, and the SSE and stdio entries use its runners.
3. The content-ops deflection and verifier servers, and the verifier's
   ChatGPT adapter (which reuses the verifier's `_lifespan`): the same, over
   streamable HTTP.
4. The CRM server: `_database_lifespan` becomes the once-per-process
   `_prepare_crm_database`, still tolerant of a failed migration 350.
5. The memory server: its Graphiti health check becomes its `_prepare`, still
   warn-only.
6. Tests: the SSE reproduction and both structural scans in
   `tests/test_mcp_shared_database.py`, and the CRM preparation tests in
   `tests/test_eom_scoped_gmail_hardening.py`, which asserted a per-session
   close.

### Review Contract

- Acceptance criteria (contract numbering):
  - 2, SSE: two SSE sessions through the SSE runner's config on the real
    read-only app. Session A ends, and B's `list_invoices` still succeeds on
    the same pool. Settled by `test_sse_session_end_keeps_shared_pool`.
  - 6, CRM tolerance: a failed migration 350 still lets the CRM server start,
    and preparation runs once. Settled by
    `test_crm_lifespan_survives_a_failing_prerequisite_migration`,
    `test_crm_lifespan_runs_migrations_when_pool_is_up` and
    `test_crm_lifespan_skips_migrations_loudly_when_pool_is_down`.
  - 8, the classes stay closed: no module under `atlas_brain/mcp` other than
    the owner references `init_database`, `close_database` or
    `DatabasePool`, or calls `get_db_pool().close` or `.initialize`. Settled
    by `test_only_shared_owner_manages_mcp_pool`. Every pool-using server
    (derived by AST, thirteen today) calls neither `uvicorn` nor its own
    `run`, and the Twilio server stays outside the class. Settled by
    `test_shared_database_entry_points_use_owner`. Both scans include
    negative controls that feed them a violating source.
- Reachability proof: criterion 2 drives uvicorn, the SSE app with its auth
  middleware, the real lifespan and the published tool.
- Affected surfaces: the ten servers above, `auth.py`, and their entry points.
- Risk areas: a server left closing the pool per session; a no-database
  server pulled into the owner; a changed CRM or memory startup behavior.
- Reviewer rules triggered: R1, R2, R5 (`atlas_brain/mcp/**`), R8.

### Boundary-change enumeration

N/A - no guard, validator or admission boundary change.

### Deployed-config probing

- No config key changes. `atlas-content-ops-marketer-mcp` picks this up on a
  runtime cutover and restart, which is an operator-approved deploy step.

### Files touched

- `atlas_brain/mcp/auth.py`
- `atlas_brain/mcp/b2b/server.py`
- `atlas_brain/mcp/calendar_server.py`
- `atlas_brain/mcp/content_ops_deflection_readonly_server.py`
- `atlas_brain/mcp/content_ops_marketer_verify_chatgpt_adapter_server.py`
- `atlas_brain/mcp/content_ops_marketer_verify_server.py`
- `atlas_brain/mcp/crm_server.py`
- `atlas_brain/mcp/email_server.py`
- `atlas_brain/mcp/intelligence_server.py`
- `atlas_brain/mcp/memory_server.py`
- `atlas_brain/mcp/scraper_server.py`
- `plans/PR-MCP-Shared-Pool-Owner-Remaining.md`
- `tests/test_eom_scoped_gmail_hardening.py`
- `tests/test_mcp_shared_database.py`

## Mechanism

The same owner as A1. Each server's `_lifespan` is
`shared_database_lifespan(prepare)`. SSE entries pass
`sse_uvicorn_config(...)` to `run_http_with_shared_database`. Streamable
HTTP entries pass the `uvicorn.Config` they already built. Every stdio entry
calls `run_stdio_with_shared_database`. The structural scans walk every
module under `atlas_brain/mcp` with `ast`, so a new server is checked without
editing a list.

## Intentional

- The Twilio server keeps `run_sse_with_auth` and `mcp.run`. It has no
  database, so the owner would open a pool it never uses.
- The scans match names and calls, not text, and each one is first run on a
  violating snippet so that a scan that sees nothing cannot pass silently.

## Deferred

- Slice B (outage reporting in the invoicing tools): its own PR.

Parked hardening: none.

## Verification

- Every database test ran on a throwaway PostgreSQL 16 cluster at
  `127.0.0.1:55439`, with every `ATLAS_DB_*` setting pinned to it; never the
  live database.
- `tests/test_mcp_shared_database.py`: 14 passed.
- Every test file that imports `atlas_brain.mcp` (36 files): 1539 passed,
  6 skipped, 15 failed. The 15 failures are the same set on main: they need
  populated tables such as `customer_services`, or are mocked provider
  expectations unrelated to lifespans.
- Mutation runs, each restored afterwards:
  - per-session close restored in the lifespan: criterion 2 fails, and SSE
    session B's `list_invoices` returns `{'error': 'Internal error'}`;
  - `close_database` imported into the calendar server: the pool scan fails;
  - the scraper's stdio entry put back on `mcp.run`: the entry-point scan
    fails.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/mcp/auth.py` | 31 |
| `atlas_brain/mcp/b2b/server.py` | 23 |
| `atlas_brain/mcp/calendar_server.py` | 22 |
| `atlas_brain/mcp/content_ops_deflection_readonly_server.py` | 27 |
| `atlas_brain/mcp/content_ops_marketer_verify_chatgpt_adapter_server.py` | 15 |
| `atlas_brain/mcp/content_ops_marketer_verify_server.py` | 27 |
| `atlas_brain/mcp/crm_server.py` | 81 |
| `atlas_brain/mcp/email_server.py` | 22 |
| `atlas_brain/mcp/intelligence_server.py` | 22 |
| `atlas_brain/mcp/memory_server.py` | 38 |
| `atlas_brain/mcp/scraper_server.py` | 22 |
| `plans/PR-MCP-Shared-Pool-Owner-Remaining.md` | 159 |
| `tests/test_eom_scoped_gmail_hardening.py` | 53 |
| `tests/test_mcp_shared_database.py` | 149 |
| **Total** | **691** |
