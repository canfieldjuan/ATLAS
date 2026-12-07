# PR-Invoicing-MCP-Outage-Reporting

## Why this slice exists

Completes Slice B of the accepted contract
`plans/PR-MCP-Shared-Database-Lifecycle.md` (#2569): contract E1 to E3 in the
invoicing MCP tools. On 2026-12-06, with the shared pool closed, the
read-only invoicing server's contact resolution swallowed the error and
answered "Customer not found", and other tools answered a bare "Internal
error". The model then reported a database outage as a fact about the
customer. B1 (#2572, `plans/PR-Storage-Unavailable-Classifier.md`) gave
Atlas one typed classifier for an unavailable database; this PR uses it in
the tools. It also implements the contract amendment E4
(`plans/PR-MCP-Retry-Safety-Contract.md`, #2574). The amendment came from
the Codex review of this PR: a retry must be offered only when it cannot
repeat an effect.

### Problem-derived contract

- Root cause:
  - `_resolve_contact_id` (`atlas_brain/mcp/invoicing_server.py`) catches
    every exception and returns `None`, so its callers answer "not found"
    during an outage. `create_invoice` then creates the invoice with no
    contact.
  - The tools' handlers answer "Internal error" with no retry signal for
    every failure.
- Correct fix must touch/change:
  - one helper that answers a tool failure with E1 (unavailable, retryable)
    or E3 (today's payload, plus `error_code: internal_error` and
    `retryable: false`);
  - contact resolution with three typed outcomes, and its four callers;
  - the draft writer's two handlers.
- Must not change:
  - tool names, input schemas and successful results;
  - validation and business-rule errors (they never reach the helper);
  - "not found" handling when the lookup really found nothing.

## Scope (this PR)

Ownership lane: mcp/shared-db-lifecycle
Slice phase: Production hardening
Max files: 7

1. `atlas_brain/mcp/invoicing_server.py`:
   - `_DATABASE_UNAVAILABLE_RESPONSE`, `_database_unavailable_json` and
     `_tool_failure_json(exc, operation, **failure_fields)`;
   - the 19 "Internal error" handlers call `_tool_failure_json` with their
     existing payload fields;
   - `_ContactResolution` (`resolved`, `not_found`, `unavailable`) from
     `_resolve_contact_id`, which re-raises a non-outage failure instead of
     swallowing it;
   - its callers: `customer_balance` and `payment_history` (which add
     `error_code: customer_not_found` only for `not_found`),
     `create_invoice` and `create_service`.
2. `atlas_brain/mcp/invoicing_draft_writer_server.py`: its two handlers use
   the same helper.
3. E4 in `atlas_brain/mcp/invoicing_server.py`:
   - `_OUTCOME_UNKNOWN_RESPONSE` and `_tool_failure_json`'s
     `repeat_would_duplicate` flag, set from the write step of
     `create_invoice`, `create_service`, and an unkeyed `record_payment`;
   - `record_payment` re-reads the invoice in its own guard after the
     commit;
   - `approve_and_send` records that an email went out before marking the
     invoice sent, and reports `sent_unrecorded`;
   - `TOOL_RETRY_CLASSES`, every published tool's declared retry class.
4. Tests:
   - `tests/test_invoicing_mcp_outage_reporting.py` (new);
   - the criterion-13 scan in `tests/test_storage_database_availability.py`
     now also requires the invoicing MCP to import the shared classifier;
   - two `approve_and_send` tests in
     `tests/test_invoicing_approve_and_send_selection.py`.
5. `.github/workflows/atlas_invoicing_checks.yml`: the new test file joins
   both triggers and the PostgreSQL-backed MCP step, so criteria 11 and 18
   run against a real database in CI (Codex review).

### Review Contract

- Acceptance criteria (contract numbering):
  - 10, unavailable reporting: with a real, never-initialized
    `DatabasePool`, `get_invoice`, `list_invoices`, `search_invoices`,
    `customer_balance`, `payment_history`, `list_pending_drafts`,
    `record_payment` and `restore_voided_invoice` each return exactly the E1
    payload, called through FastMCP. Settled by
    `test_invoicing_tools_report_database_unavailable`, and on the read-only
    server by `test_readonly_tools_report_database_unavailable`.
    `restore_voided_invoice` stops before any Gmail read (the test's
    transport fails if reached).
  - 11, three outcomes: `customer_balance` and `payment_history` return
    found for a known email (case-insensitive), `customer_not_found` for an
    unknown one, and `database_unavailable` with the pool down, on a real
    throwaway schema. Settled by `test_contact_resolution_three_outcomes`.
    During an outage `create_invoice` neither drops the contact nor inserts
    an invoice: settled by
    `test_create_invoice_does_not_drop_the_contact_during_an_outage`.
  - 12, other failures: an unexpected exception keeps "Internal error" and
    the tool's payload, plus `error_code: internal_error` and
    `retryable: false`. Settled by `test_unexpected_error_keeps_internal_error`.
    An unexpected contact-lookup failure is never "not found": settled by
    `test_unexpected_contact_lookup_failure_is_never_not_found`.
  - 13, one classifier: the invoicing MCP imports
    `atlas_brain.storage.availability`. Settled by
    `test_unavailable_classifier_single_owner`.
  - 17, outcome unknown: an outage at the write step of `create_invoice`,
    `create_service` and an unkeyed `record_payment` answers the
    outcome-unknown payload. A keyed `record_payment`, and an outage before
    the write (the invoice lookup), answer E1. Settled by
    `test_unsafe_writes_report_outcome_unknown`.
  - 18, committed then the re-read failed: on a real schema, a payment
    commits, the invoice re-read loses its connection, and the call answers
    success with `invoice_status: "unknown"` and exactly one payment row.
    Settled by `test_record_payment_refresh_outage_reports_success_once`.
  - 19, every published tool of the three servers is declared in
    `TOOL_RETRY_CLASSES`. There are no stale entries, and every read-only
    tool is a read. Settled by
    `test_every_invoicing_tool_declares_a_retry_class`, with a negative
    control.
  - 20, delivered then the status update failed: one email is sent, marking
    the invoice sent fails, and the entry is `sent_unrecorded` with
    `retryable: false`, the invoice still a draft. Settled by
    `test_approve_and_send_status_failure_after_send_is_not_retryable`. A
    failure before the send keeps today's error: settled by
    `test_approve_and_send_failure_before_send_keeps_retry_safe_error`.
- Reachability proof: every test calls the published tools through
  `mcp.call_tool`, with real repositories and the real CRM provider.
- Affected surfaces: the invoicing write, read-only and draft-writer MCP
  tools' failure payloads; contact resolution.
- Risk areas: an outage still reported as "not found"; a non-outage reported
  as retryable; an invoice created without its contact; a changed success
  payload.
- Reviewer rules triggered: R1, R2, R3, R5 (`atlas_brain/mcp/**`), R8.

### Boundary-change enumeration

- Boundary path/seam: `_tool_failure_json` (failure classification for the
  invoicing tools) and `_resolve_contact_id` (contact-resolution outcome).
- Replaced-path behaviors: the swallow-all `except` in contact resolution is
  replaced by an outage-only catch that returns `unavailable`. Every other
  exception now propagates to the tool's handler as E3.
- Guard-relevant fields: the exception, via
  `is_database_unavailable_error`; the CRM search result.
- Caller x input shape: the 8 criterion-10 tools x a dead pool; both
  balance tools x {known, unknown, dead pool}; `create_invoice` x a CRM
  outage with invoices up; `customer_balance` and `create_service` x a
  non-outage CRM failure.

### Deployed-config probing

N/A - no guard/config boundary change. No config keys. The running MCP units
pick this up only on an operator-approved cutover and restart.

### Files touched

- `.github/workflows/atlas_invoicing_checks.yml`
- `atlas_brain/mcp/invoicing_draft_writer_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `plans/PR-Invoicing-MCP-Outage-Reporting.md`
- `tests/test_invoicing_approve_and_send_selection.py`
- `tests/test_invoicing_mcp_outage_reporting.py`
- `tests/test_storage_database_availability.py`

## Mechanism

`_tool_failure_json` is called from each handler's `except` block with that
handler's existing failure fields. It asks the shared classifier: an
unavailable database answers the fixed E1 payload. Anything else is logged
with its traceback and answers the existing payload with "Internal error",
`error_code: internal_error` and `retryable: false`. `_resolve_contact_id`
catches only an outage (returning `unavailable`) and lets any other failure
propagate. Its callers resolve inside their `try`, so a non-outage lookup
failure becomes E3, never "not found".

E4 adds a `repeat_would_duplicate` flag to `_tool_failure_json`, set from
the write step of the three repeat-duplicating writes, which turns an outage
into the non-retryable outcome-unknown payload. `record_payment` marks
`write_started` before the commit and guards its post-commit re-read.
`approve_and_send` sets `email_sent` after the provider accepts the email.
`TOOL_RETRY_CLASSES` is the declared table the criterion-19 test checks.

## Intentional

- E1 replaces the whole payload, as the contract specifies, with no empty
  `invoices: []` or `balance: null`. An empty list during an outage would
  read as "no invoices".
- `create_invoice` keeps creating a contact-less invoice when the lookup
  really finds nothing (today's behavior), but refuses with E1 when the
  lookup could not run.
- The 17 unused `exc` bindings in `invoicing_server.py` (ruff F841 on main)
  are now used by the helper, so the file's F findings go from 17 to 0.

## Deferred

- Small-model ergonomics for the invoicing MCP (the second contract).
- The cutover and restart of the running MCP units: operator-approved.

Parked hardening: none.

## Verification

- `tests/test_invoicing_mcp_outage_reporting.py`,
  `tests/test_storage_database_availability.py` and
  `tests/test_invoicing_approve_and_send_selection.py`: 59 passed.
- Every test file that imports `atlas_brain.mcp`, plus the storage
  classifier and pool tests (39 files): 1576 passed, 6 skipped, 15 failed.
  The 15 failures are the identical set on main: they need populated tables
  such as `customer_services`, or are mocked provider expectations unrelated
  to this change.
- Every database test ran on a throwaway PostgreSQL 16 cluster at
  `127.0.0.1:55439`, with every `ATLAS_DB_*` setting pinned to it; never the
  live database.
- The unit gate's full run first failed
  `test_unexpected_contact_lookup_failure_is_never_not_found`, which passes
  alone. The cause: an earlier test leaves a re-imported
  `atlas_brain.services.crm_provider` in `sys.modules`, and the test had
  swapped the orphaned copy it bound at import. Every swap in the file now
  resolves the module live. Re-running the same file ordering locally (the
  test files up to this one, CI's database settings): this file has 0
  failures, and the only change in the failure list is this test passing.
- Mutation runs, each restored afterwards:
  - contact resolution swallowing every error again: criteria 10 (both
    balance tools), 11 and 12 fail;
  - `_tool_failure_json` without the classifier: criterion 10 fails for the
    other six tools and the read-only `get_invoice`;
  - `create_invoice` treating an outage as "no contact": the invoice is
    created without its contact, and its test fails. An earlier version of
    that test used a dead pool, where the later insert failed anyway, so the
    mutation survived. The test now keeps invoices up and fails only the
    contact lookup;
  - E4, one mutation per clause, each failing exactly its test:
    `record_payment`'s flag dropped (17), its guarded re-read removed (18),
    `create_invoice`'s flag dropped (17), `create_service`'s flag dropped
    (17), `email_sent` never set (20), and a table entry removed (19).

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_invoicing_checks.yml` | 3 |
| `atlas_brain/mcp/invoicing_draft_writer_server.py` | 10 |
| `atlas_brain/mcp/invoicing_server.py` | 285 |
| `plans/PR-Invoicing-MCP-Outage-Reporting.md` | 244 |
| `tests/test_invoicing_approve_and_send_selection.py` | 48 |
| `tests/test_invoicing_mcp_outage_reporting.py` | 438 |
| `tests/test_storage_database_availability.py` | 6 |
| **Total** | **1034** |
