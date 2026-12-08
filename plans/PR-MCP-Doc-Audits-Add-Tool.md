# PR-MCP-Doc-Audits-Add-Tool

## Why this slice exists

The accepted contract `plans/PR-Invoicing-MCP-Small-Model-Contract.md`
(#2575) asks for D1: the read-only and draft-writer invoicing servers
publish the write server's own read tool functions, registered with
`mcp.add_tool(fn)`, instead of wrapping them. Slice 1, part 2 does this for
`get_invoice`, `list_invoices` and `search_invoices`.

The two CLAUDE.md audits that the local pre-push gate and the post-merge
`pre-push-audit-main` job run only recognise `@mcp.tool` decorators:
- `scripts/audit_claude_md_claims.py`, which checks tool counts;
- `scripts/audit_mcp_tool_names_match_docs.py`, which checks tool names.

With part 2 applied, they report the read-only server as 5 tools when it
publishes 8, and they flag `get_invoice`, `list_invoices` and
`search_invoices` as documented but missing. This PR lands first, so
part 2 can pass the gate.

### Problem-derived contract

- Root cause: each audit has its own copy of "which tools does this module
  register". One counts decorator lines with a regex, the other walks
  decorated functions. Neither reads `mcp.add_tool` calls, which FastMCP
  publishes exactly like decorated functions.
- The correct fix must touch: one owner for reading a module's tool
  registrations, covering both FastMCP forms, used by both audits.
- Must not change: the audits' verdicts on today's servers, or their output
  format.

## Scope (this PR)

Ownership lane: invoicing/mcp-small-model
Slice phase: Vertical slice
Max files: 6

1. `scripts/_mcp_tool_registrations.py` (new):
   `registered_tool_names(path)` returns the names registered by
   `@mcp.tool` functions (bare or called) and by `mcp.add_tool(fn)` calls,
   under `name=` when it is given. An `add_tool` argument whose name cannot
   be read raises.
2. `scripts/audit_claude_md_claims.py`: `count_registered_tools` (was
   `count_decorators`) counts the distinct registered names.
3. `scripts/audit_mcp_tool_names_match_docs.py`: `tool_names_in_file` reads
   the same owner.
4. Tests:
   - `tests/test_audit_claude_md_claims.py` covers `add_tool` counting and
     refusal, and pins the real read-only server at 8;
   - `tests/test_pre_push_audit.py` copies the helper into its fixture
     repository.

### Review Contract

- Acceptance criteria:
  - **`add_tool` counts.** A module registers tools through `add_tool` (an
    attribute, a bare name, `name=`, and a duplicate), an `add_tool` on a
    non-`mcp` receiver, and a decorated function. It counts 4 tools, with
    the expected names. Settled by
    `test_count_registered_tools_counts_add_tool_registrations`.
  - **Unreadable registration refused.** `mcp.add_tool(make_tool())`
    raises. Settled by
    `test_registered_tool_names_refuses_an_unreadable_add_tool`.
  - **Every name form read or refused (Codex review).**
    - Generated over registration forms (decorator, `add_tool`) x name
      sources (absent, `None`, a literal, a variable, a call, an f-string,
      an integer) x placement (keyword, positional), plus `**kwargs`,
      `*args`, bare decorators and `fn=`.
    - The oracle comes from FastMCP's signatures: an absent or `None` name
      publishes the function's name, a literal publishes itself, and
      anything else raises.
    - Settled by
      `test_registered_tool_names_reads_or_refuses_every_name_form`. Four
      mutants each fail it:
      - an unreadable name falling back;
      - the positional slot ignored;
      - `**kwargs` ignored;
      - `None` read as a name.
    - A fifth, an explicit `*args` check, was an equivalent mutant (the
      starred argument fills the name slot and is refused there), so that
      check was removed.
  - **Today's verdicts unchanged.** The existing decorator tests pass, both
    audits pass on main, and the read-only server counts 8. Settled by the
    existing tests and
    `test_invoicing_readonly_server_count_includes_shared_registrations`.
- Reachability: the tests load the real scripts. `pre_push_audit.sh` runs
  them in `tests/test_pre_push_audit.py`.
- Affected surfaces: the two doc audits.
- Risk areas: an audit that passes while the docs drift from the published
  tools.
- Reviewer rules triggered: R1, R2, R10 (audit scripts), R13 (the Codex finding names a class).

### Deployed-config probing

N/A: tooling only. No runtime or config change.

### Files touched

- `plans/PR-MCP-Doc-Audits-Add-Tool.md`
- `scripts/_mcp_tool_registrations.py`
- `scripts/audit_claude_md_claims.py`
- `scripts/audit_mcp_tool_names_match_docs.py`
- `tests/test_audit_claude_md_claims.py`
- `tests/test_pre_push_audit.py`

## Mechanism

- **An AST walk** (it was a regex over lines in the count audit) reads the
  `ast.Call` of each registration. It matches the structure FastMCP
  executes, not a text shape.
- `mechanism: one AST reader shared by both audits | strongest available
  (a real parser of the module) | justified`.
- `restriction: a registration whose published name is not readable (a
  non-literal name, **kwargs, an unreadable function) fails the audit |
  kept: a guessed name would let the docs drift unnoticed`.

## Intentional

- **Counts are distinct names,** because FastMCP publishes one tool per
  name.
- **`@mcp.tool(name=...)` now counts under its `name`,** as FastMCP
  publishes it. No server uses that form today.

## Deferred

- Parked hardening: none.

## Verification

- pytest over `tests/test_audit_claude_md_claims.py`,
  `tests/test_audit_mcp_tool_names_match_docs.py` and
  `tests/test_pre_push_audit.py`.
- `python scripts/audit_claude_md_claims.py` and
  `python scripts/audit_mcp_tool_names_match_docs.py` on this branch.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-MCP-Doc-Audits-Add-Tool.md` | 146 |
| `scripts/_mcp_tool_registrations.py` | 86 |
| `scripts/audit_claude_md_claims.py` | 18 |
| `scripts/audit_mcp_tool_names_match_docs.py` | 21 |
| `tests/test_audit_claude_md_claims.py` | 106 |
| `tests/test_pre_push_audit.py` | 1 |
| **Total** | **378** |
