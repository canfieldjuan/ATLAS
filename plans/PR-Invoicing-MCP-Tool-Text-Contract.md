# PR-Invoicing-MCP-Tool-Text-Contract

## Why this slice exists

An amendment to the accepted contract
`plans/PR-Invoicing-MCP-Small-Model-Contract.md` (#2575). It adds behaviors
D4 and D5 and criteria 17 and 18. The contract's three slices are merged
(#2579 to #2583) and deployed. The operator asked for this amendment on
2026-12-08 ("Yes, draft it"). Its implementation needs the operator's
acceptance first.

What prompted it. After the slice 3 deploy, a strong model reviewed the
read-only connector, and two of its findings held up against the code:
- `list_pending_drafts` tells the model what `approve_and_send` does, three
  times. That tool is not on the read-only server, and it is not on the draft
  writer either, which also publishes `list_pending_drafts`. A model that
  follows the description calls a tool its server does not have.
- The model read services whose `next_invoice_date` was the first day of the
  current month as months that should already have been invoiced. They were
  not late. The run on the 1st had billed the month before, and the current
  month is billed on the 1st of next month. No published text says what
  either service date means, so even a strong model guessed wrong.

### Problem-derived contract

Each root cause was checked against main (a798b1964).

1. **A shared description is written for one server.**
   - D1 registers the write server's own function on the read-only and
     draft-writer servers, so a description is published wherever its tool
     is (`atlas_brain/mcp/invoicing_readonly_server.py:79-87`,
     `atlas_brain/mcp/invoicing_draft_writer_server.py:417-418`).
   - `list_pending_drafts`' description
     (`atlas_brain/mcp/invoicing_server.py:1976-1989`) names
     `approve_and_send`, which only the write server registers.
   - Nothing compares a published text with its server's tool list.
   - A scan of every published description and the instructions of the
     three servers found no other case. It checked the name of every
     function registered with a `tool` decorator under `atlas_brain/mcp`,
     not only the invoicing ones.
2. **The service dates are undocumented, and they mean less than their names
   suggest.**
   - Both are `DATE` columns
     (`atlas_brain/storage/migrations/048_customer_services.sql:24-25`).
   - The only writer is the monthly invoice run
     (`atlas_brain/autonomous/tasks/monthly_invoice_generation.py:533-542`,
     through `customer_service.py:259`). After the run creates a month's
     invoice for a service, `last_invoiced_at` becomes the last day of that
     month and `next_invoice_date` the first day of the next.
   - That update can fail after the invoice exists. The run logs the failure
     and moves on (`:541-542`). A rerun finds the invoice by its source
     reference and skips it (`:349-359`) without repairing the dates. (Added
     from Codex review of this PR.) So the dates record what the run
     recorded, not what was invoiced.
   - No code decides anything from `next_invoice_date`. On the 1st, the run
     bills the previous calendar month for every active auto-invoice service
     (`:169`), whatever that date says.
   - A month the run skips leaves both dates as they were:
     - a Per Hour or Per Visit service with no matching calendar events
       (`:263-279`);
     - a customer already invoiced for the month another way (`:385-401`);
     - an invoice that failed to create (`:448-451`).
   - A service the run has never billed has both dates null.
   - `list_services` and `get_service` (`invoicing_server.py:1703`, `:1737`)
     return both fields without a word on what they mean.

The correct fix must touch:
1. `list_pending_drafts`' description, so it is true on every server that
   publishes it.
2. A test over the servers' registered tools and instructions, so that no
   published text can name a tool its server lacks. This keeps the class
   closed.
3. The descriptions of `list_services` and `get_service`, with what both
   dates mean and how to read them.

Must not change:
- D1. It stays one registration and one description per shared tool, with
  no copy per server.
- Any tool's name, inputs, output or behavior. This amendment changes text
  only.
- What the monthly run bills or writes.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 1

Contract only, no runtime change. One implementation slice follows, citing
this document and #2575 as the accepted contract.

### Behavior (the amendment)

- **D4. A published text names only tools its server publishes.**
  - Every tool description and the instructions of each invoicing server
    (write, read-only, draft writer) name only tools registered on that
    server.
  - Under D1, a shared tool's description is published on every server that
    registers the tool. So it names only tools that all of those servers
    register.
  - Guidance that holds on one server only goes in that server's
    instructions, or in a tool only that server publishes.
  - `list_pending_drafts` keeps everything it says, but no longer names the
    tool:
    - drafts are not owed yet;
    - `blockers` are what stop a draft from being sent (`needs_hours`,
      `no_email`);
    - `warnings` mean the draft can be sent but is worth a look;
    - test drafts are listed, flagged `is_test`, because sending would mail
      them.
- **D5. The service dates say what they mean.** `list_services`'
  description states, at minimum:
  - `last_invoiced_at`: the last day of the most recent month the monthly
    invoice run recorded as billed for this service. It is null if the run
    has recorded none.
  - `next_invoice_date`: the first day of the month after that, which is the
    next month the run would bill. The run on the 1st of each month bills
    the month before it. So when every finished month was billed and
    recorded, `next_invoice_date` is the first day of the current month.
  - The dates are the run's record, not proof of an invoice:
    - a Per Hour or Per Visit service is billed only for months with
      matching calendar events, and a month without them moves neither
      date;
    - a month the run skips for another reason (`auto_invoice` off, the
      service not active, the month invoiced another way) moves neither
      date;
    - the run can create a month's invoice and then fail to record it, and
      a rerun does not repair the dates.
  - So a `next_invoice_date` earlier than the first day of the current
    month, or a null `last_invoiced_at`, says only that the run recorded no
    billing for some finished month. Whether that month was invoiced is
    answered by the customer's invoices (`search_invoices` with the
    service's `contact_id`), never by these dates alone.
  - `get_service`'s description says that its fields mean what
    `list_services` says.

### Review Contract

This PR is reviewed as a contract: is each new behavior decidable, and is
each criterion able to settle it?
- Acceptance criteria, continuing #2575's numbering:
  - **17, D4.** Settled by `test_published_text_names_only_its_own_tools`.
    - The test reads each of the three servers' registered tools through
      FastMCP `list_tools`, plus its `instructions`.
    - It looks for the union of the three servers' registered tool names,
      derived at test time, so a tool added later is covered.
    - It splits each text into whole identifiers. Every identifier in that
      union must be registered on the server that publishes the text. A
      name inside a longer identifier is not a mention.
    - Negative control (mutation run, restored): restoring the old
      `list_pending_drafts` description fails the test on the read-only and
      draft-writer servers, and not on the write server.
    - Positive control: `receivables_summary`'s description names
      `list_pending_drafts`, both servers that publish it register that
      tool, and the test passes it.
  - **18, D5.** Two parts:
    - **The text is published.** `test_read_tool_descriptions_route`
      (criterion 14) gains the D5 phrases: `last_invoiced_at`,
      `next_invoice_date` and "first day of the current month" for
      `list_services`, and "list_services" for `get_service`. It checks them
      on both servers that publish the two tools.
    - **The text is true.**
      - The billed case is already settled by the real-database harness
        `test_isolated_legacy_writer_creates_one_draft_and_deduplicates`
        (`tests/test_legacy_monthly_autoinvoice_writer_harness.py:568-572`).
        After it bills April, the dates are 04-30 and 05-01.
      - A new `test_skipped_month_leaves_service_dates_unchanged` runs the
        monthly run once for each skip path: a Per Visit service with no
        matching events, a customer already invoiced for the month another
        way, and an invoice that fails to create. Each time it asserts that
        the service is never passed to `mark_invoiced`. Removing any one
        skip's early exit fails it (mutation run, one per path, restored).
      - The same test covers the unrecorded path. `mark_invoiced` raises
        after the invoice is created, and the run still reports the invoice
        created. A rerun for the same month skips the existing invoice and
        does not call `mark_invoiced`. This is the behavior D5's "not proof
        of an invoice" describes. A later writer fix that repairs the dates
        must update D5 and this case together.
- Reachability: criterion 17 reads the published tools and instructions
  through FastMCP, as a client sees them. Criterion 18's text check does
  the same.
- Affected surfaces (this PR): `plans/` only.
- Risk areas:
  - a description that is true on one server and wrong on another;
  - a date meaning stated more strongly than the run guarantees.
- Reviewer rules triggered: R14. The implementation slice triggers R1, R2,
  R5 (`atlas_brain/mcp/**`) and R3 (invoicing).

### Restriction review

- **A shared description names only tools every one of its servers
  registers.** Need: the description is published on each of those servers,
  and on a server without the tool, a model calls a tool that does not
  exist. A lighter option would be a description per server, but that
  breaks D1, which exists so the two servers cannot describe a tool
  differently. Kept.
- Not imposed:
  - removing `approve_and_send` from the write server's text (it has that
    tool);
  - a ban on naming other servers' tools. None are named today, and D4
    checks names only against the server publishing them.

### Closure declarations

- The class of published texts that name a tool absent from their server:
  CLOSED, ENUMERATED.
  - The texts are every tool description and the instructions of the three
    invoicing servers, read from their registrations.
  - The names checked are the three servers' registered tools, derived at
    test time, so criterion 17 covers a tool or a server text added later.
  - Names of other Atlas MCP servers' tools are outside the check. The scan
    in "Problem-derived contract" found none in these texts. Including them
    would make this test import every MCP server.

### Files touched

- `plans/PR-Invoicing-MCP-Tool-Text-Contract.md`

## Mechanism

The implementation slice:
- rewrites `list_pending_drafts`' docstring without the tool name (D4);
- extends the `list_services` and `get_service` docstrings (D5). Both stay
  function docstrings, because D1's `add_tool` publishes the function's own
  docstring;
- adds `test_published_text_names_only_its_own_tools` and the D5 phrases to
  the read-model tests, plus the generator test for a skipped month;
- requires a restart of 8060, 8065 and 8072 and of the draft-writer unit,
  and a connector refresh where a client caches descriptions. Both are
  operator steps.

## Intentional

- An amendment document, not an edit to the merged contract, so the
  accepted text stays as accepted and this change is reviewed on its own.
- Text, not a new field. D5 explains the two dates that exist. It does not
  add a derived "months not billed" field to service rows.

## Deferred

- **A view of unbilled work** (services with a finished month not billed),
  as the review suggested. It would add a new field or tool, which is a
  product decision for the operator. D5 gives a model what it needs to spot
  such a service from today's fields.
- **The dates' writer.**
  - `mark_invoiced` overwrites the dates unconditionally
    (`customer_service.py:259`). A run for an older month that was never
    billed (the `billing_month` override) would move both dates backward.
  - A failed date update is never repaired: a rerun skips the existing
    invoice (`monthly_invoice_generation.py:349-359`).
  - Both fixes belong in the writer, as a separate slice. D5 describes the
    dates as the run records them today.
- The implementation, after acceptance.

Parked hardening: none.

## Verification

- A private-data scan of this file found no customer names, invoice numbers
  or amounts.
- The tool-name scan cited in "Problem-derived contract" ran against the
  three servers' registered tools on a798b1964.
- `bash scripts/push_pr.sh` runs the managed local review.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Invoicing-MCP-Tool-Text-Contract.md` | 270 |
| **Total** | **270** |
