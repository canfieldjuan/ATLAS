# PR-Invoicing-MCP-Structured-Line-Items

## Why this slice exists

Operator request (2026-12-05, "Yes let's fix it"): line-item edits to EOM
invoices must go through the invoicing MCP instead of side scripts.

During October and November 2026 invoicing, every `update_invoice` call that
carried `line_items` failed, so line-item edits were made by scripts that call
`InvoiceRepository.update_invoice` directly. Recorded failures (session
transcript, INV-2026-Oct-0542):

- `line_items` sent as a JSON array: rejected at the MCP boundary with
  `Input should be a valid string [type=string_type, input_type=list]`.
- The same array double-encoded as a string: passed the boundary, then
  `json.loads` produced a `str`, the repository iterated it, and the tool
  returned `{"success": false, "error": "Internal error"}`.

Diff budget: the total is over the 400-line soft cap because of this plan and
the test matrix. Production code is about 120 lines across the two servers;
the tests are one parametrized matrix (shape x entry path x tool) plus the
schema, boundary-value and draft-writer cases the Review Contract names.

### Problem-derived contract

- Root cause: `create_invoice` and `update_invoice` in
  `atlas_brain/mcp/invoicing_server.py` declare `line_items` as `str` holding
  JSON text. The published input schema therefore says "string", it cannot
  describe the item shape, and clients that send structured JSON (Claude Code
  turns a JSON-looking argument into an array) are rejected before the tool
  runs. Inside the tool, `json.loads` is the only check, so any JSON value
  that is not a list of objects (a string, an object, an item with a
  non-numeric quantity) reaches the repository and surfaces as
  "Internal error". It is worse for the update tools: FastMCP
  (`mcp/server/fastmcp/utilities/func_metadata.py`, `pre_parse_json`) parses
  JSON text into a list for any parameter whose annotation is not exactly
  `str`, so an `Optional[str]` parameter rejects a valid array even when it
  is sent as text. `update_invoice` and the draft-writer server's
  `update_draft_invoice` (same `Optional[str]` declaration) therefore cannot
  change line items through MCP at all; the `str`-typed create tools accept
  text but reject arrays. This fixes the root: the parameter type at each MCP
  owner.
- Correct fix must touch/change:
  1. One typed line-item model and one admission function in
     `invoicing_server.py`, used by both `create_invoice` and
     `update_invoice`, so the published schema is an array of line-item
     objects and every entry path (MCP array, MCP JSON string, direct Python
     call such as the draft-writer's delegation) is validated by the same
     decision before any repository call.
  2. Rejected input returns a specific error and never reaches the repository.
  3. The draft-writer server's `create_draft_invoice` and
     `update_draft_invoice` declare the same line-item type. Update keeps
     delegating to `update_invoice` (which admits it); create keeps its own
     stricter validator (`_parse_line_items`), fed plain dicts.
  4. Tests through the real FastMCP entrypoints (`mcp.call_tool`,
     `mcp.list_tools`) of both servers with a fake repository.
- Must not change: `InvoiceRepository` (`create`, `update_invoice`, amount
  and subtotal recalculation); which line-item keys are stored (unrecognized
  keys such as `date`, `kind`, `flat_fee`, `discount`, `rate` pass through
  unchanged); sign of quantities and prices (credit lines with a negative
  price stay allowed); omitted or `null` `line_items` on update leaves lines
  unchanged; an empty list stays allowed; every other tool and the read-only
  server; the draft-writer server's stricter create rules (at least one line,
  description required, non-negative numbers) and its error messages for
  direct calls; its update path's delegation to `update_invoice`.

## Scope (this PR)

Ownership lane: eom/invoicing-mcp
Slice phase: Functional validation

Phase note: the invoicing flow is shipped; real November use showed the
line-item edit path does not work through MCP, so this proves that path on
representative inputs.

1. `create_invoice.line_items` and `update_invoice.line_items` accept a JSON
   array of line-item objects (and, for existing callers, a JSON string of that
   array). The published schema declares the array and its item shape.
2. One admission function validates every entry path; invalid input gets a
   specific error and no write.
3. The draft-writer server's two line-item tools accept the same array form,
   so its update tool can change line items through MCP again.
4. Tests through both servers' `mcp` objects with a fake repository prove
   both sides of the admission boundary, enrolled in the invoicing CI
   workflow.

### Review Contract

- Acceptance criteria:
  1. `mcp.list_tools()` publishes `line_items` for `create_invoice` and
     `update_invoice` with an `array` branch whose items carry `description`,
     `quantity`, `unit_price` and `date` -- settled by
     `tests/test_invoicing_mcp_line_items.py::test_line_items_schema_is_an_array_of_objects`.
  2. `mcp.call_tool("update_invoice", {"line_items": [...]})` with an array
     reaches `repo.update_invoice` with the same items as plain dicts
     (numbers as floats, `date` and unrecognized keys kept) and returns
     `success: true` -- settled by `test_update_accepts_array`.
  3. The JSON-string form of the same array, through MCP and through a direct
     Python call, reaches the repository with identical items -- settled by
     `test_update_accepts_json_string_and_direct_calls`.
  4. Each rejected shape (item not an object; quantity or unit_price that is
     boolean, null, non-numeric text, NaN or Infinity; non-string
     description; double-encoded string; invalid JSON; a JSON value that is
     not an array; 101 items) fails on every entry path and the fake
     repository records no call -- settled by
     `test_rejected_line_items_never_reach_the_repository` (parametrized over
     shape x entry path).
  5. A negative `unit_price` (credit line), 100 items, and an empty list are
     admitted -- settled by `test_boundary_values_admitted`.
  6. `update_invoice` with `line_items` omitted, `null` or `""` calls the
     repository with `line_items=None` -- settled by
     `test_update_without_line_items_leaves_lines_unchanged`.
  7. `create_invoice` admits the array form and passes plain dicts to
     `repo.create` -- settled by `test_create_accepts_array`.
  8. `draft_writer.mcp.call_tool("update_draft_invoice", ...)` with
     `line_items` as an array or as JSON text reaches `repo.update_invoice`
     with plain dicts (both are rejected on main) -- settled by
     `test_draft_writer_update_accepts_array_and_text`.
  9. `draft_writer.mcp.call_tool("create_draft_invoice", ...)` with an array
     reaches `repo.create`, and a negative price is still rejected there --
     settled by `test_draft_writer_create_accepts_array_keeps_its_rules`.
  10. Removing the admission call from `update_invoice` makes criterion 4's
      direct-path cases fail (mutation run recorded under Verification).
  11. A generated matrix (field keys x value families x transport
      containers x both tools, `itertools.product`) agrees on every case
      with `_spec_oracle`, which restates the line-item spec without calling
      the code under test: admitted lines are stored as the oracle predicts,
      rejected lines never reach the repository -- settled by
      `test_generated_admission_matches_the_line_item_spec`.
- Reachability proof: real entrypoint `atlas_brain.mcp.invoicing_server.mcp`
  (`call_tool` / `list_tools`) in tests. After merge and deploy of
  `atlas-invoicing-mcp.service`, the live tool listing shows the array schema
  (read-only check); the first live array edit is the next real draft change
  (Kinder Morgan or FireFly November), not a synthetic write.
- Affected surfaces: `atlas_brain/mcp/invoicing_server.py` (`create_invoice`,
  `update_invoice`, new model and admission function);
  `atlas_brain/mcp/invoicing_draft_writer_server.py` (`create_draft_invoice`,
  `update_draft_invoice` signatures; `_parse_line_items` accepts admitted
  model instances).
- Risk areas: money-path admission (line items set invoice totals); backward
  compatibility for string callers; error-shape change for over-limit input;
  key preservation on round-trips of stored lines.
- Reviewer rules triggered: R1, R2, R3, R5, R8, R14. R3 and R8 come from
  the invoicing rows: no authorization, auth middleware, idempotency-key or
  concurrency behavior changes here (`create_draft_invoice` still looks up
  its idempotency key before writing). R14 because the change is a parser
  admission rule.

### Boundary-change enumeration

- Boundary path/seam: `invoicing_server._admit_line_items` (new), called by
  `create_invoice` and `update_invoice` before any repository call; FastMCP
  argument validation from the typed signature in front of it.
- Replaced-path behaviors: `json.loads(line_items)` plus the in-function
  100-item check in both tools.
- Guard-relevant fields: `quantity`, `unit_price` (finite numbers or numeric
  text; they set the totals), `description` (string), `date` (string);
  list length.
- Caller x input shape: {MCP client of the full server, MCP client of the
  draft-writer server, direct Python call} x {array of objects, JSON string
  of that array, omitted/null/"" (update only), malformed shapes in
  criterion 4}.

Closure declaration:

- Recognized line-item fields {description, quantity, unit_price, date}:
  CLOSED, ENUMERATED -- authored here from the readers of stored line items
  (`InvoiceRepository` subtotal, `atlas_brain/services/invoice_pdf.py`,
  `atlas_brain/templates/email/invoice.py`). Outside the set: any other key passes
  through unchanged. That is the safe side because stored lines are an open
  dict (`commercial_billing_approvals.py` writes `kind`; the PDF reads
  `flat_fee`, `discount`, `rate`), the repository computes totals only from
  `quantity` and `unit_price`, and dropping keys would lose data on an edit.
- Accepted transport shapes {array of objects, JSON string of an array,
  omitted/null/"" on update}: CLOSED, ENUMERATED, authored here. Outside the
  set: rejected with a specific error and no repository call (fail-closed on
  the money path).

### Deployed-config probing

N/A - no env or config input; the admission rule has no configurable value.

### Files touched

- `.github/workflows/atlas_invoicing_checks.yml`
- `atlas_brain/mcp/invoicing_draft_writer_server.py`
- `atlas_brain/mcp/invoicing_server.py`
- `plans/PR-Invoicing-MCP-Structured-Line-Items.md`
- `tests/test_invoicing_mcp_line_items.py`

## Mechanism

```python
Money = Annotated[Decimal, Field(allow_inf_nan=False),
                  PlainSerializer(float, return_type=float)]

class InvoiceLineItemInput(BaseModel):
    model_config = ConfigDict(extra="allow")   # keep date/kind/flat_fee/...
    description: Optional[str] = None
    quantity: Money = Decimal(1)
    unit_price: Money = Decimal(0)
    date: Optional[str] = None

InvoiceLineItems = Annotated[list[InvoiceLineItemInput], Field(max_length=100)]

def _admit_line_items(value) -> tuple[list[dict] | None, str | None]:
    # str -> TypeAdapter.validate_json; list -> validate_python
    # returns [item.model_dump(exclude_unset=True)] or a specific error
```

Both tools declare `line_items: Union[InvoiceLineItems, str]` (optional on
update). FastMCP validates arrays against the model before the tool runs;
inside, `_admit_line_items` re-validates whatever arrived (model instances,
plain dicts from a direct call, or a JSON string) so direct Python callers
get the same rule. `exclude_unset` keeps absent fields absent, so the
repository's own defaults still apply. `Decimal` input accepts numbers and
numeric text (stored commercial lines carry `"97.00"`) and rejects booleans,
null, NaN and Infinity; it is serialized back to `float`, matching what MCP
callers store today.

## Intentional

- The JSON-string form stays accepted: the draft-writer server passes its
  string through, and existing clients may send strings. Same pattern as
  `approve_and_send.invoice_ids`.
- Over-limit arrays are now rejected by FastMCP at the boundary (a tool
  error) instead of the in-function `success: false` message; the
  `approve_and_send` boundary tests already use this shape.
- No new restrictions on the full server: no sign rule, no required
  description, empty list still allowed. Each would block a current use
  (credit lines, existing drafts) without a demonstrated need.
- No change to `InvoiceRepository`; the defect is at the MCP boundary.

## Deferred

- Draft-writer server: `update_draft_invoice` does not apply the server's
  own non-negative and description rules (it delegates to `update_invoice`,
  which allows credits). That is a policy gap, not this transport defect;
  follow-up issue to be filed when this PR opens.
- Other MCP servers with JSON-text parameters (`mcp/b2b/write_intelligence.py`,
  `corrections.py`, `scrape_targets.py`, `reports.py`, `products.py`):
  same transport class, different owners. Any declared `Optional[str]` is
  hit by the same FastMCP pre-parse. Listed in the same follow-up issue.

Parking predicate: findings outside the two `line_items` parameters of the
full invoicing server are parked.
Parked hardening: none.

## Verification

Run locally on 2026-12-05 with no database (fake repositories;
`ATLAS_RECEIVABLES_TEST_DATABASE_URL` unset):

- `pytest tests/test_invoicing_readonly_mcp.py tests/test_invoicing_readonly_oauth.py
  tests/test_invoicing_draft_writer_mcp.py tests/test_invoicing_draft_writer_oauth.py
  tests/test_invoicing_mcp_line_items.py tests/test_invoicing_approve_and_send_selection.py -q`
  -> 163 passed, 24 skipped (before the generated matrix was added).
- `pytest tests/test_invoicing_mcp_line_items.py -q` -> 532 passed, of which
  416 are the generated matrix (20 admitted and 32 rejected key x value
  pairs, each across four containers and two tools). The skips are the approve_and_send tests that
  need the receivables test database; CI runs them against its Postgres
  service.
- Baseline: the new update tests copied onto unmodified `origin/main` ->
  6 failed (`update_invoice` with an array, with JSON text through MCP, and
  through direct calls; `update_draft_invoice` with an array and with JSON
  text), confirming the defect.
- Mutation (criterion 10): `_admit_line_items` replaced by a pass-through
  through a pytest plugin -> 48 rejection cases fail: every direct-path case
  except invalid JSON (the pass-through still rejects that), plus the
  double-encoded and bare-number text cases through MCP. The remaining
  MCP-path cases stay rejected by the typed signature, which is the second
  half of the fix. The same mutant fails 144 of the 416 generated cases.
- `bash scripts/check_ascii_python.sh` -> exit 0.
- `python scripts/check_guard_class_closure.py --base origin/main --strict`:
  the first run passed only because nothing was committed yet; once
  committed it flagged `invoicing_server.py` for lacking a generated test,
  which criterion 11 adds. Re-run result is recorded in the PR body.
- `tests/test_invoicing_mcp_line_items.py` is enrolled in
  `.github/workflows/atlas_invoicing_checks.yml` (triggers and the
  "invoicing MCP + OAuth surface tests" step) so CI runs it as a blocking
  check.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_invoicing_checks.yml` | 3 |
| `atlas_brain/mcp/invoicing_draft_writer_server.py` | 16 |
| `atlas_brain/mcp/invoicing_server.py` | 105 |
| `plans/PR-Invoicing-MCP-Structured-Line-Items.md` | 292 |
| `tests/test_invoicing_mcp_line_items.py` | 359 |
| **Total** | **775** |
