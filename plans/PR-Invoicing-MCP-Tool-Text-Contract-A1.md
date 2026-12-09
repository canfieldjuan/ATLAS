# PR-Invoicing-MCP-Tool-Text-Contract-A1

## Why this slice exists

Amendment A1 to the accepted contract amendment
`plans/PR-Invoicing-MCP-Tool-Text-Contract.md` (#2584, accepted
2026-12-08). Contract only, no runtime change. It was found while
implementing D4, before any implementation was pushed. Per the contract-first
rule, a decision the implementation needs is recorded in the contract before
the code that depends on it.

### Problem-derived contract

- Root cause:
  - The implementation scanned each published tool in full, not only its
    description, and found one more text that breaks D4's rule.
    `InvoiceLineItemInput`'s class docstring
    (`atlas_brain/mcp/invoicing_server.py:119`) names `create_invoice` and
    `update_invoice`.
  - Pydantic publishes that docstring as the description of the line-item
    schema under `$defs`. The draft writer's `create_draft_invoice` and
    `update_draft_invoice` take the model, so the draft writer publishes
    the text, and it registers neither tool.
  - The scan in the contract's "Problem-derived contract" read only tool
    descriptions and instructions, so it missed this. Criterion 17 as
    written would miss it too.
- The correct fix must:
  - widen the texts D4 covers to everything a server publishes;
  - make criterion 17 read that surface;
  - add a negative control for the new case.
- Must not change: D4's rule or its reason, D5, criterion 18, or anything
  else the accepted contract says.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 1

### Behavior (A1)

- **D4 covers everything a server publishes.** That is every string in
  each tool that `list_tools` returns (name, description, input and output
  schemas, annotations), in every prompt, resource and resource template,
  and the instructions. The three servers publish no prompts, resources or
  resource templates today.
- **Criterion 17 reads that same surface through FastMCP.** A text a model
  reads is a text a model acts on, wherever the client shows it. The
  schema is walked as data; only its leaf strings are split into
  identifiers.
- **Criterion 17's controls gain one case.** Restoring the old
  `InvoiceLineItemInput` docstring fails the test on the draft-writer
  server only. The write server registers both tools it names, and the
  read-only server publishes no tool that takes the model.
- **Closure is over that full surface.** Where the contract's "Closure
  declarations" says the texts are "every tool description and the
  instructions", A1 supersedes it.
- **The fixed docstring keeps its meaning:** one line, as the tools that
  create or edit an invoice accept it, with unknown keys kept as given.

### Review Contract

- A1 is settled by the implementation slice's criterion 17 test and its
  negative control described above. No test ships in this PR.
- Affected surfaces: none at runtime. The implementation slice changes the
  line-item schema description on the write and draft-writer servers.
- Risk areas: none; text only.

### Files touched

- `plans/PR-Invoicing-MCP-Tool-Text-Contract-A1.md`

## Mechanism

- Criterion 17 walks FastMCP's listing as structured data. Only leaf
  strings, which are prose, are tokenized into identifiers.
- `mechanism: FastMCP's listing walked structurally, an identifier
  tokenizer only over its prose leaves | strongest available at this owner
  | justified (no parser exists for prose; an identifier is a lexical,
  bounded token)`.
- `restriction: D4's rule, unchanged. The contract's restriction review
  gives its need: a model calls a tool that does not exist. A1 widens the
  texts it covers, not the rule.`

## Intentional

- **A separate amendment document, not an edit to the merged contract.**
  The accepted text stays as accepted, and this change is reviewed on its
  own, as #2584 amended #2575.
- **A1 follows acceptance.** D4's rule and reason are unchanged; A1 makes
  the scan match what the rule already says a model reads.

## Deferred

- The implementation: one slice that implements D4 with A1, and D5.

## Verification

- At main 4d79d1b6d, a scan of each server's full `list_tools` output
  found two breaks:
  - `list_pending_drafts` naming `approve_and_send` on the read-only and
    draft-writer servers, which the contract already covers;
  - the line-item schema description naming `create_invoice` and
    `update_invoice` on the draft writer, which A1 adds.
- A private-data scan of this document found no customer names, invoice
  numbers or amounts.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Invoicing-MCP-Tool-Text-Contract-A1.md` | 113 |
| **Total** | **113** |
