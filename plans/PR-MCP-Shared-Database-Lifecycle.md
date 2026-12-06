# PR-MCP-Shared-Database-Lifecycle

## Why this slice exists

Operator request (2026-12-06, "Yes, write it"), after a review of the
invoicing MCP from a small model's point of view.

The failure, seen on 2026-12-06 on the local read-only invoicing server:
- At 13:27:40 one client's MCP session ended. The server logged
  `Terminating session`, then `Closing database pool`, then
  `Database pool closed`.
- Another client's later calls then failed:
  - `customer_balance` and `payment_history` logged
    `Contact resolution failed: Database pool not initialized` and answered
    "Customer not found";
  - `payment_history` raised `DatabaseUnavailableError` and answered
    "Internal error".
- The model reported a database outage as a fact about the customer.

### Problem-derived contract

- Root cause, layer 1: the pool is owned by the MCP session, not the process.
  - In mcp SDK 1.26.0, over streamable HTTP (stateful) and over SSE, the
    low-level `Server.run` runs once per client session, and FastMCP's
    `lifespan` runs inside it (`mcp/server/lowlevel/server.py:657`). The
    streamable HTTP session manager starts a new `app.run` for each session.
  - Twelve MCP modules initialize the process-global pool
    (`get_db_pool()`, `atlas_brain/storage/database.py`) in that lifespan and
    close it when it exits. So any session ending closes the pool every other
    session is using.
  - `DatabasePool.initialize` has no lock, so sessions that start together
    can race to create two pools.
  - Servers that prepare the database in the lifespan repeat that work for
    every session:
    - the invoicing write server and the draft writer run the migration chain
      and the receivables readiness check;
    - the CRM server applies migration 350.
- Root cause, layer 2: outages are masked as wrong facts.
  - `_resolve_contact_id` (`atlas_brain/mcp/invoicing_server.py:257-277`)
    swallows every exception and returns `None`, so its callers answer
    "Customer not found" during an outage.
  - The other invoicing tools' handlers answer a bare "Internal error" with
    no retry signal.
- The correct fix must touch:
  1. One owner of the shared pool for MCP servers: the process. The owner
     initializes the pool and runs the server's existing preparation once per
     process, before the first session is served, and closes the pool once
     when the process stops. Starting or ending a session never creates a
     second pool, re-prepares, or closes the pool.
  2. Every module in the class (defined in "Closure declarations") moves to
     that owner. A structural test keeps the class closed.
  3. Initialization is serialized: one pool per process, even when sessions
     start concurrently.
  4. The invoicing tools (write, read-only and draft writer) report an
     unavailable database as its own retryable outcome. Contact resolution
     tells "no such customer" apart from "the lookup failed".
- Must not change:
  - tool names, input schemas, or successful results;
  - stdio behavior, where one process is one session (initialize at start,
    close at exit);
  - the CRM server's tolerance of a failed migration 350 (it degrades, not
    aborts);
  - the auth middleware;
  - which migrations each server applies;
  - servers running with database persistence disabled, which keep running
    without a pool as today.

## Scope (this PR)

Ownership lane: mcp/shared-db-lifecycle
Slice phase: Production hardening

Contract only, no runtime change. The implementation lands as two stacked
slices, each citing this document as the accepted contract:
- **Slice A: the pool owner.**
  - a new module, `atlas_brain/mcp/_shared_database`;
  - the twelve modules' lifespans and HTTP entry points (including the
    shared SSE runner `run_sse_with_auth` in `atlas_brain/mcp/auth.py`) move
    to it;
  - the structural, concurrency and lifecycle tests.
- **Slice B: outage reporting in the invoicing tools.**
  - the outage classifier is reused;
  - contact resolution gets a typed outcome;
  - the error-semantics tests.

The twelve modules in the class today, derived as described in "Closure
declarations":
- `atlas_brain/mcp/b2b/server.py`
- `atlas_brain/mcp/calendar_server.py`
- `atlas_brain/mcp/content_ops_deflection_readonly_server.py`
- `atlas_brain/mcp/content_ops_marketer_verify_server.py`
- `atlas_brain/mcp/crm_server.py`
- `atlas_brain/mcp/email_server.py`
- `atlas_brain/mcp/intelligence_server.py`
- `atlas_brain/mcp/invoicing_draft_writer_server.py`
- `atlas_brain/mcp/invoicing_readonly_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `atlas_brain/mcp/memory_server.py`
- `atlas_brain/mcp/scraper_server.py`

Eleven of them call `close_database` directly. The draft writer reaches it
through the invoicing server's `_database_lifespan`. The structural test, not
this list, is the authority.

### Behavior (the contract)

**Process lifecycle:**
- **P1. HTTP startup.** Under streamable HTTP or SSE, the process does two
  things once, before the server accepts its first request: it initializes
  the shared pool, and it runs that server's existing preparation.
  - The invoicing write server and draft writer prepare with the migration
    chain plus receivables readiness.
  - The CRM server prepares with migration 350, failures tolerated as today.
  - The other servers have no preparation.
  - If initialization or a required preparation fails, the process exits
    non-zero (systemd restarts it) rather than serving sessions that fail.
- **P2. Session end.** A session ending never closes the pool. A later
  session uses the same pool object.
- **P3. Shutdown.** Process shutdown closes the pool exactly once, after the
  session manager has stopped.
- **P4. stdio.** Externally unchanged: the pool is initialized and prepared
  when the process starts and closed when it exits.
- **P5. Concurrent starts.** Concurrent session starts never create a second
  pool. Initialization and preparation are serialized by one lock in the
  owner. Sessions that arrive while it runs wait for it, then share its
  result. If it failed, they get the same failure.
- **P6. Persistence disabled.** With database persistence disabled, P1 to P5
  hold with "no pool": servers start and run as they do today.

**Outage reporting (invoicing write, read-only and draft writer tools):**
- **E1. Database unavailable.** When a tool's database access fails because
  the database is unavailable, the tool returns
  `{"success": false, "error_code": "database_unavailable", "retryable": true, "error": "The invoicing database is unavailable; retry shortly."}`
  instead of "Internal error" or "not found". "Unavailable" is decided by the
  existing classifier `_is_database_unavailable_error`
  (`atlas_brain/eom_api/receivables.py:149`, set at `:41-48`), moved to a
  shared owner rather than copied.
- **E2. Contact resolution.** Resolution returns one of three outcomes:
  `resolved`, `not_found` (the CRM lookup completed and matched nothing) or
  `unavailable` (E1).
  - `customer_balance` and `payment_history` answer
    `error_code: "customer_not_found"` only for `not_found`.
  - `create_invoice` and `create_service` keep their current "no contact"
    handling for `not_found`, and report E1 for `unavailable`.
- **E3. Other failures.** Every other unexpected failure keeps its
  "Internal error" text and adds `error_code: "internal_error"` and
  `retryable: false`. These are additive fields only.

**Execution model** (`AGENTS.md` 3k.4; the components are the ASGI lifespan
of the uvicorn-served app, one `asyncio.Lock` and the asyncpg pool):
- **Readiness.** Process startup awaits the owner's readiness: lock, then
  initialize once, then prepare once.
- **Session hooks.** Each FastMCP session lifespan only awaits the same
  readiness. It never closes the pool.
- **Shutdown.** The app's lifespan exit stops the session manager first, then
  calls the owner's close.
- **Interleavings this admits:**
  - concurrent session starts: they wait on the lock, then share one result;
  - a session ending while others query: nothing is closed;
  - shutdown while sessions are open: the session manager's exit cancels
    them before the pool closes.
- **Invariant across every admitted interleaving:** while the process serves
  any session, there is at most one pool, it is the same object for every
  session, and it is initialized (unless persistence is disabled).

### Review Contract

This PR is reviewed as a contract. Each criterion asks whether the contract is
decidable and complete enough to review the implementation against it.
- Every behavior (P1 to P6, E1 to E3) says what happens and what never
  happens. Settled by "Behavior (the contract)".
- Every implementation criterion below names the test that settles it.
  Settled by "Implementation acceptance criteria".
- The execution model names its components, the interleavings it admits, and
  the invariant over them. Settled by "Execution model".
- The module class is derived, not hand-listed, and the test keeps it closed.
  Settled by "Closure declarations".
- Restrictions have stated needs. Settled by "Restriction review".
- No customer names, invoice numbers or amounts appear in this public file.
  Settled by the scan in Verification.
- Affected surfaces (this PR): `plans/` only.
- Risk areas: a contract that lets a closed pool, a second pool or a masked
  outage survive the implementation.
- Reviewer rules triggered: R14. The implementation slices trigger R1, R2, R5
  (`atlas_brain/mcp/**`), R3 and R8 (invoicing; lock and lifecycle).

### Implementation acceptance criteria

Slice A:
1. **The reproduction.** Two concurrent streamable HTTP sessions run against
   the real read-only invoicing app, served by uvicorn on an ephemeral port
   and backed by a throwaway Postgres schema. Session A closes. Session B's
   database tool call then succeeds, and the pool object is unchanged.
   Settled by `test_session_end_keeps_shared_pool_for_other_sessions`. The
   same test fails with the old lifespan restored (mutation run).
2. **SSE.** The same holds over SSE through the shared runner `run_sse_with_auth`.
   Settled by `test_sse_session_end_keeps_shared_pool`.
3. **One pool.** Twenty sessions started concurrently produce exactly one
   pool, by the owner's creation counter. Settled by
   `test_concurrent_session_starts_create_one_pool`. The test fails with the
   lock removed (mutation run).
4. **Prepare once.** The invoicing write server's migration and readiness
   functions each run once across three sessions. Settled by
   `test_preparation_runs_once_per_process`, through the existing
   `_database_lifespan` dependency parameters.
5. **Fail fast.** A failing required preparation makes app startup raise, and
   no request is served. Settled by
   `test_required_preparation_failure_fails_startup`.
6. **CRM tolerance.** A failed migration 350 still lets the CRM server start.
   Settled by the existing CRM lifespan tests, which keep passing.
7. **stdio.** The pool is initialized at start and closed at exit through the
   owner. Settled by `test_stdio_lifecycle_initializes_and_closes_once`.
8. **The class stays closed.** No module under `atlas_brain/mcp` other than
   the owner calls `close_database`, `init_database` or `DatabasePool.close`.
   Settled by `test_only_shared_owner_manages_mcp_pool`, an AST scan that
   derives the module set at test time.
9. **Shutdown.** The pool closes once, after the session manager stops.
   Settled by `test_shutdown_closes_pool_after_sessions`.

Slice B:

10. **Unavailable reporting.** With the pool uninitialized (a real
    `DatabasePool` that was never initialized, no patching), these tools
    return E1:
    - `get_invoice`, `list_invoices`, `search_invoices`, `customer_balance`,
      `payment_history`, `list_pending_drafts`, `record_payment` and
      `restore_voided_invoice`.

    Settled by `test_invoicing_tools_report_database_unavailable`.
11. **Three outcomes.** `customer_balance` and `payment_history` each return:
    - `found` for a known email;
    - `customer_not_found` for an unknown one;
    - `database_unavailable` while the pool is down.

    Settled by `test_contact_resolution_three_outcomes`.
12. **Other failures.** An unexpected exception still answers "Internal
    error", with `error_code: internal_error` and `retryable: false`. Settled
    by `test_unexpected_error_keeps_internal_error`.
13. **One classifier.** The classifier exists once and is imported by both
    receivables and the invoicing MCP. Settled by
    `test_unavailable_classifier_single_owner`.

- Reachability: the reproduction (criterion 1) drives the live HTTP path, from
  uvicorn through the app, its lifespan and the session manager to the tool.
  Criterion 10 drives the published tools.

### Restriction review

- **Fail fast on startup** when a required preparation fails. Today the server
  starts and every session fails. Failing at startup surfaces the failure to
  systemd and its logs and never serves write tools on an unverified schema.
  Kept. Servers with tolerant or no preparation are unchanged.
- **Only the owner may open or close the pool** (structural test). This is
  what keeps the class from coming back. Kept.
- **Not imposed:**
  - reference counting or closing the pool when idle. No need is shown;
    process lifetime is enough.
  - a retry inside the tools. The caller decides from `retryable`.

### Closure declarations

- The module class (pool managers under `atlas_brain/mcp`):
  1. CLOSED. Membership is every module there that opens or closes the shared
     pool.
  2. DERIVED. The structural test computes it at test time by AST scan of
     every Python module under `atlas_brain/mcp`; the list in Scope is a
     snapshot.
  3. A new module that opens or closes the pool outside the owner fails the
     test. This is the safe side: the pool can never be closed by a session
     again.
- The unavailable-error classes:
  1. CLOSED, as enumerated by `_DATABASE_UNAVAILABLE_ERRORS` and the
     interface-message prefixes and suffixes.
  2. ENUMERATED, from that existing owner, which is reused rather than copied.
  3. An unrecognized failure is reported as `internal_error` with
     `retryable: false`, which is today's behavior. Unknown failures are
     never reported as "not found".

### Deployed-config probing

These running units serve HTTP and are affected:
- `atlas-invoicing-mcp` (streamable HTTP, 8060);
- `atlas-invoicing-readonly-mcp` (8065) and
  `atlas-invoicing-readonly-local-mcp` (8072);
- `atlas-content-ops-marketer-mcp`.

No config key changes. Each unit needs a restart after deploy, and the
deploy probe is criterion 1's scenario run against 8072 with two clients.

### Files touched

- `plans/PR-MCP-Shared-Database-Lifecycle.md`

## Mechanism

The owner module holds four things:
- the lock;
- a creation counter;
- a once-per-process `ensure_ready(prepare)`;
- `close()`.

`wrap_app_with_shared_database(app, prepare)` composes an ASGI lifespan: it
runs `ensure_ready` before the app's own lifespan (the session manager), and
calls `close` after it exits. The SSE runner and every streamable HTTP entry
point wrap their app with it. Each module's FastMCP lifespan becomes
`await ensure_ready(prepare)`, then `yield`, with no close. The stdio entry
points call `close` after `mcp.run` returns.

Slice B moves `_is_database_unavailable_error` to one shared module.
`_resolve_contact_id` returns a typed outcome, and one helper builds the
E1/E3 payloads for the invoicing tools' handlers.

## Intentional

- Server-side only. Client-side truncation of long tool output (one client
  appends `... (truncated)`) is not this slice's concern.
- One contract, two implementation slices. Each stays near the PR-size rule.
- Process lifetime, not reference counting. Idle sessions cost nothing, and
  churning the pool would re-run preparation.

## Deferred

- Small-model ergonomics for the invoicing MCP (the second contract):
  - a receivables summary tool;
  - compact list results with paging and an honest truncation flag;
  - computed payment state and days past due;
  - test invoices hidden by default;
  - tool descriptions that state which tool to use.
- Data cleanup (one customer record's name, test invoices on a real
  customer): operator decisions.
- Parking predicate: anything that does not change pool ownership or outage
  reporting. Parked hardening: none.

## Verification

- A private-data scan of this file found nothing.
- `bash scripts/push_pr.sh` runs the managed local review.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-MCP-Shared-Database-Lifecycle.md` | 344 |
| **Total** | **344** |
