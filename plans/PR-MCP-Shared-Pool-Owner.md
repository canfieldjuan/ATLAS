# PR-MCP-Shared-Pool-Owner

## Why this slice exists

Implements Slice A of the accepted contract
`plans/PR-MCP-Shared-Database-Lifecycle.md` (#2569, accepted by the operator
2026-12-06), for the three invoicing servers. On 2026-12-06 one client's MCP
session ending on the local read-only invoicing server closed the shared
database pool, and another client's calls then failed as "Customer not found"
and "Internal error".

Slice A is split in two so each PR stays near the operator's ~1,000-line
rule. This PR (A1) adds the owner and moves the invoicing write, read-only
and draft-writer servers to it: the servers in the incident. The next PR (A2)
moves the other ten pool-using servers and the SSE runner, and adds the
structural closure scans (see Deferred).

### Problem-derived contract

- Root cause: in mcp SDK 1.26.0 a FastMCP `lifespan` runs once per client
  session over streamable HTTP and SSE, and these servers initialized and
  closed the process-global pool in it. Any session ending closed the pool
  for every other session, and initialization had no lock.
- Correct fix must touch/change: one owner of the pool per process
  (`atlas_brain/mcp/_shared_database`), which initializes and prepares once
  before serving and closes once after the session manager stops; each
  server's lifespan only awaits that readiness; HTTP and stdio entry points
  run through the owner's runners.
- Must not change: tool names, schemas and results; which migrations each
  server applies (the draft writer keeps its narrower set); the auth
  middleware; stdio's external behavior; servers outside this PR.

## Scope (this PR)

Ownership lane: mcp/shared-db-lifecycle
Slice phase: Production hardening

1. `atlas_brain/mcp/_shared_database.py` (new): `SharedDatabaseOwner`
   (`ensure_ready(prepare)`, `close()`), `shared_database_lifespan`, and the
   HTTP and stdio runners.
2. `invoicing_server.py`: `_database_lifespan` becomes the once-per-process
   `_prepare_invoicing_database`, and both entry points use the runners.
3. `invoicing_readonly_server.py` and `invoicing_draft_writer_server.py`: the
   same, with the draft writer keeping its own migrations and draft-schema
   check.
4. Tests: `tests/test_mcp_shared_database.py` (new), and the existing
   preparation tests in `tests/test_receivables.py` and
   `tests/test_invoicing_draft_writer_mcp.py`, which asserted the per-session
   close this PR removes.

### Review Contract

- Acceptance criteria (contract numbering):
  - 1, the reproduction: two streamable HTTP sessions on the real read-only
    app, served by uvicorn on an ephemeral port over a throwaway schema.
    Session A ends, and B's `list_invoices` still succeeds on the same pool.
    Settled by `test_session_end_keeps_shared_pool_for_other_sessions`.
  - 3, one pool: twenty concurrent session starts create one pool. Settled by
    `test_concurrent_session_starts_create_one_pool`. Waiters share a failed
    attempt, and a later caller retries: settled by
    `test_waiters_share_a_failed_attempt_and_later_callers_retry`.
  - 4, prepare once: settled by `test_preparation_runs_once_per_process`. The
    draft writer's narrower set is kept: settled by
    `test_draft_writer_lifespan_now_migrates_and_verifies_readiness`.
  - 5, fail fast: settled by `test_required_preparation_failure_fails_startup`
    and `test_required_preparation_failure_exits_the_entry_point_non_zero`,
    which runs the real `python -m atlas_brain.mcp.invoicing_server --sse`.
  - 7, stdio closes in its own loop: settled by
    `test_stdio_lifecycle_initializes_and_closes_once`.
  - 9, shutdown closes once, after the sessions end: settled by
    `test_shutdown_closes_pool_after_sessions`.
  - Execution model (`AGENTS.md` 3k.4): the contract's model. The invariant
    "one initialized pool, the same object for every session" is the
    assertion in criteria 1 and 3.
- Reachability proof: criterion 1 drives uvicorn, the app, the session
  manager, the real lifespan and the published tool; criterion 5 runs the
  module's own `__main__`.
- Affected surfaces: the three invoicing MCP servers and their entry points.
- Risk areas: a pool closed by a session, a second pool, preparation skipped
  or repeated, a startup failure that exits 0.
- Reviewer rules triggered: R1, R2, R5 (`atlas_brain/mcp/**`), R3, R8.

### Boundary-change enumeration

N/A - no guard, validator or admission boundary change.

### Deployed-config probing

- No config key changes. `atlas-invoicing-mcp` (8060) and the read-only units
  (8065, 8072) pick this up only on a runtime cutover and restart, which is an
  operator-approved deploy step after merge.

### Restriction review

- One process serves one preparation: a second `ensure_ready` with a
  different `prepare` raises. Need: the owner prepares once per process, so a
  different preparation would otherwise be silently skipped, and a server's
  required migrations would never run. No deployment runs two MCP servers in
  one process. Kept.
- Fail fast on a failed required preparation (contract P1). Kept.

### Files touched

- `atlas_brain/mcp/_shared_database.py`
- `atlas_brain/mcp/invoicing_draft_writer_server.py`
- `atlas_brain/mcp/invoicing_readonly_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `plans/PR-MCP-Shared-Pool-Owner.md`
- `tests/test_invoicing_draft_writer_mcp.py`
- `tests/test_mcp_shared_database.py`
- `tests/test_receivables.py`

## Mechanism

`SharedDatabaseOwner.ensure_ready(prepare)` takes one lock. It initializes
the pool, counts a creation, and runs `prepare` once. Callers that waited
while an attempt failed raise that failure; a later caller retries.
`shared_database_lifespan(prepare)` is each server's FastMCP lifespan: it
awaits readiness and never closes.

`serve_http_with_shared_database(server, prepare)` awaits readiness before
uvicorn's `Server.serve`, because uvicorn 0.40.0 returns normally after a
lifespan startup failure, which would exit 0 under `Restart=on-failure`. It
closes the pool in `finally`, after `Server.serve` has stopped the session
manager. `serve_stdio_with_shared_database` does the same around
`run_stdio_async` in one loop, since asyncpg's close needs the loop that
created the pool.

## Intentional

- Split Slice A into A1 and A2 for the size rule. A1 covers the incident's
  servers end to end; A2 completes the class and closes it structurally.
- The async HTTP runner takes a `uvicorn.Server`, so tests can stop the
  server they hold. The synchronous entry wrapper takes the config.
- The reproduction waits on the real lifespan's exit (a delegating wrapper
  on the low-level server), not a sleep. The SDK keeps terminated sessions in
  its session map, so the map's size is no signal.

## Deferred

- A2 (next PR, `plans/PR-MCP-Shared-Pool-Owner-Remaining.md`): the other ten
  pool-using servers (b2b, calendar, CRM, email, intelligence, memory,
  scraper, the content-ops deflection and verifier servers, and the verifier's
  ChatGPT adapter); `sse_uvicorn_config` for the SSE runner; contract
  criteria 2, 6 and 8.
- Slice B (outage reporting): its own PR after A2.

Parked hardening: none.

## Verification

- `tests/test_mcp_shared_database.py`: 9 passed on a throwaway PostgreSQL 16
  cluster at `127.0.0.1:55439`, never the live database.
- With the invoicing, receivables, draft-writer, read-only, OAuth-launcher,
  verifier and CRM-hardening suites: 889 passed, 1 skipped.
- Mutation runs, each restored afterwards:
  - per-session close restored in the lifespan: criterion 1 fails, and B's
    `list_invoices` returns `{'error': 'Internal error'}`;
  - lock removed: criterion 3 fails with 20 pools;
  - stdio close moved after a synchronous run: criterion 7 fails with
    "Event loop is closed".

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/mcp/_shared_database.py` | 201 |
| `atlas_brain/mcp/invoicing_draft_writer_server.py` | 51 |
| `atlas_brain/mcp/invoicing_readonly_server.py` | 27 |
| `atlas_brain/mcp/invoicing_server.py` | 80 |
| `plans/PR-MCP-Shared-Pool-Owner.md` | 175 |
| `tests/test_invoicing_draft_writer_mcp.py` | 28 |
| `tests/test_mcp_shared_database.py` | 448 |
| `tests/test_receivables.py` | 92 |
| **Total** | **1102** |
