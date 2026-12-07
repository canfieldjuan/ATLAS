# PR-Storage-Unavailable-Classifier

## Why this slice exists

Implements the storage half of Slice B of the accepted contract
`plans/PR-MCP-Shared-Database-Lifecycle.md` (#2569): contract E1's single,
typed answer to "is the database unavailable?". On 2026-12-06 an outage on
the read-only invoicing server was reported to the model as "Customer not
found" and "Internal error". Telling an outage apart from a real failure
first needs a classifier that recognizes the outages these paths actually
produce. The existing one, copied identically into two receivables modules,
misses two of them.

Slice B is split in two for the ~1,000-line rule. This PR (B1) is the
storage layer. The next PR (B2) uses it in the invoicing MCP tools: the E1
and E3 payloads and the three-outcome contact resolution.

### Problem-derived contract

- Root cause:
  - `DatabasePool` raises a bare `RuntimeError("Database pool not
    initialized")` when the pool was never initialized or has been closed.
    That is what contact resolution hit in the incident, and no classifier
    recognizes it.
  - The invoice repository wraps connection failures in
    `DatabaseOperationError`, whose typed `cause` the classifier never reads.
  - The classifier exists twice, identically, in
    `atlas_brain/eom_api/receivables.py` and
    `atlas_brain/api/invoicing/receivables.py`.
- Correct fix must touch/change:
  - type the outage at its producer;
  - give the classifier one owner that reads a wrapped `cause`;
  - point both receivables modules at that owner.
- Must not change:
  - the asyncpg interface-message and network rules, which move unchanged;
  - `except RuntimeError` callers of `DatabasePool`;
  - the commercial billing and receipt services' own tuples (Deferred in
    the contract).

## Scope (this PR)

Ownership lane: mcp/shared-db-lifecycle
Slice phase: Production hardening

1. `atlas_brain/storage/exceptions.py`: `DatabasePoolNotInitializedError`, a
   subclass of both `DatabaseUnavailableError` and `RuntimeError`, keeping
   the message "Database pool not initialized".
2. `atlas_brain/storage/database.py`: all eight not-initialized checks raise
   it (`acquire`, `acquire_raw`, `execute`, `executemany`, `fetch`,
   `fetchrow`, `fetchval`, `transaction`).
3. `atlas_brain/storage/availability.py` (new):
   `is_database_unavailable_error` and `DATABASE_UNAVAILABLE_ERRORS`, moved
   from receivables. A `DatabaseOperationError` is classified by its typed
   `cause`, unwrapping at most eight levels.
4. Both receivables modules import them and delete their copies.
5. `tests/test_storage_database_availability.py` (new).

### Review Contract

- Acceptance criteria (contract numbering):
  - 13, one classifier: no module under `atlas_brain` but
    `atlas_brain/storage/availability.py` defines it, and both receivables
    modules import it. Settled by `test_unavailable_classifier_single_owner`,
    an AST scan with a negative control.
  - 14, typed at the producer: each of the eight methods on a
    never-initialized real `DatabasePool` raises
    `DatabasePoolNotInitializedError`, which is a `RuntimeError` and is
    classified unavailable. Settled by
    `test_uninitialized_pool_raises_typed_unavailable_error`. The existing
    `tests/test_database_pool.py` check, which expects a `RuntimeError`,
    keeps passing. Untyped text is not matched: settled by
    `test_untyped_not_initialized_text_is_not_matched`.
  - 15, wrapped causes, both sides: a wrapped connection failure, closed
    connection or uninitialized pool is unavailable; a wrapped unique
    violation, a busy-connection interface error, a `ValueError` or a
    "No row returned" is not. Settled by
    `test_operation_error_classified_by_cause`. The depth bound holds at 8
    and stops at 9: settled by
    `test_wrapped_cause_depth_is_bounded_on_both_sides`.
  - 16, receivables consequence: both receivables `_call` wrappers answer
    503 `database_unavailable` for an uninitialized real pool and for a
    wrapped connection failure, and still re-raise a wrapped programming
    error. Settled by `test_receivables_uninitialized_pool_returns_503`.
  - Class closure (`docs/GUARD_CLASS_CLOSURE.md` requirement 3): a generated
    product of exception families x `DatabaseOperationError` wrappers (depth
    0 to 9) x interface-message tokens under casing and affix modifiers is
    checked against a spec oracle written independently of the
    implementation. Settled by
    `test_availability_classifier_matches_spec_oracle_across_wrappers`
    (470 generated cases).
- Reachability proof: criterion 16 drives each surface's real `_call` with a
  real `DatabasePool`.
- Affected surfaces: `DatabasePool`; both receivables HTTP surfaces;
  services whose tuples include `DatabaseUnavailableError` (they now report
  an uninitialized pool as unavailable instead of letting a `RuntimeError`
  escape).
- Risk areas: an outage still missed; a non-outage newly reported as one; a
  caller that relied on a bare `RuntimeError`.
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/api/invoicing/**`), R14.

### Boundary-change enumeration

- Boundary path/seam: the database-unavailable classifier
  (`is_database_unavailable_error`), used by the receivables HTTP wrappers.
- Replaced-path behaviors: the two receivables copies are deleted. Their
  rules (exception tuple, interface prefixes and suffixes, network errnos)
  move unchanged, and the existing
  `test_receivables_api_maps_database_outage_classes_to_503` keeps passing.
- Guard-relevant fields: the exception type; `DatabaseOperationError.cause`;
  the asyncpg `InterfaceError` message (unchanged rules).
- Caller x input shape: each receivables `_call` x {uninitialized pool,
  wrapped connection failure, wrapped programming error}, in criterion 16.

### Deployed-config probing

N/A - no guard/config boundary change. No config keys; the classifier has
no configuration.

### Files touched

- `atlas_brain/api/invoicing/receivables.py`
- `atlas_brain/eom_api/receivables.py`
- `atlas_brain/storage/availability.py`
- `atlas_brain/storage/database.py`
- `atlas_brain/storage/exceptions.py`
- `plans/PR-Storage-Unavailable-Classifier.md`
- `tests/test_storage_database_availability.py`

## Mechanism

`DatabasePool` raises the typed error. Because it is a
`DatabaseUnavailableError`, every classifier that lists that class (the
shared one, and the commercial billing and receipt services' own tuples)
recognizes it. Because it is a `RuntimeError`, existing handlers still catch
it. The shared classifier first unwraps `DatabaseOperationError` through its
typed `cause` (bounded), then applies the moved rules unchanged. Both
receivables modules import it under their old private names, so their call
sites do not change.

## Intentional

- Typed at the producer, not text: a `RuntimeError` with the same message
  from another module (the brand and vendor registries raise one) is not
  classified. Those are outside the invoicing paths.
- The seven commercial billing and receipt services keep their own tuples,
  which treat every `DatabaseOperationError` as unavailable. Moving them
  onto the shared classifier would change their behavior. They gain the
  typed not-initialized error through `DatabaseUnavailableError` without
  edits (the contract's Deferred).

## Deferred

- B2 (next PR): the invoicing MCP tools report E1 and E3, and contact
  resolution returns resolved, not found or unavailable (contract
  criteria 10 to 12).

Parked hardening: none.

## Verification

- `tests/test_storage_database_availability.py` with `tests/test_database_pool.py`:
  17 passed.
- With `tests/test_database_pool.py`, the receivables, commercial billing,
  receipt, shared-pool and invoicing suites (14 files): 735 passed.
- Suites that catch `StorageError` or `DatabaseUnavailableError`, or that
  build uninitialized pools (20 files): 1348 passed, 5 skipped, 5 failed.
  The 5 are `tests/test_live_autonomous.py` tests, which fail identically on
  main: they need the live database's tables, and every `ATLAS_DB_*` setting
  was pinned to the throwaway cluster.
- Every database test ran on a throwaway PostgreSQL 16 cluster at
  `127.0.0.1:55439`; never the live database.
- Mutation runs, each restored afterwards:
  - cause unwrapping removed: criteria 15 and 16 fail;
  - `fetch` back to a bare `RuntimeError`: criteria 14 (`fetch`) and 16 fail;
  - depth bound off by one: the bound test fails;
  - one interface prefix dropped from the moved rules: the oracle test fails.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/api/invoicing/receivables.py` | 59 |
| `atlas_brain/eom_api/receivables.py` | 59 |
| `atlas_brain/storage/availability.py` | 91 |
| `atlas_brain/storage/database.py` | 21 |
| `atlas_brain/storage/exceptions.py` | 14 |
| `plans/PR-Storage-Unavailable-Classifier.md` | 189 |
| `tests/test_storage_database_availability.py` | 280 |
| **Total** | **713** |
