# PR-Test-PIL-Stub-Isolation

## Why this slice exists

27 test files put a mock under `PIL` and `PIL.Image` in `sys.modules`
when pytest imports them. The entry stays for the whole pytest process. Any
library that reads a real attribute from `PIL` on import then fails in
whichever test file is collected next: pypdf reads `PIL.__version__`, so on
#2592 `tests/test_invoice_pdf.py` failed to collect in the full suite and
the unit gate went red. #2592 worked around it inside that one file with an
import helper and listed the stubs as deferred. This slice removes the cause.

The stubs protect nothing. No Python file under `atlas_brain`,
`atlas_comms`, the extracted packages or `scripts` imports `PIL`, and
Pillow is pinned in `requirements.txt`, which the unit gate installs.

Introducing condition: the entries were copied between test files as part of
a list of "heavy" modules after the code that used `PIL` was removed (one
file's comment says so), and nothing checks the list against what the code
imports.

### Problem-derived contract

- Root cause: test files replace an installed, unused package with a mock in
  process-wide state at import time.
- Correct fix must touch/change: every test file that names `PIL` or
  `PIL.Image` in a `sys.modules` stub list, so none does; the workaround
  in `tests/test_invoice_pdf.py`, which is then dead; and a check that
  fails when a test file names `PIL` as a module to stub again.
- Must not change: any other entry in those stub lists; any test body; any
  file outside `tests` and `plans`; the unit-gate baseline.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process

1. The `PIL` and `PIL.Image` entries are removed from the stub lists of
   27 test files. Every other entry in each list is untouched.
2. `tests/test_invoice_pdf.py` imports `PdfReader` from pypdf directly.
   The import helper, its test and the three imports only they used are
   removed.
3. `tests/test_no_pil_module_stub.py` is added: a source scan over every
   test file, a check on the running process, and a test of the scan itself.

### Review Contract

- Acceptance criteria:
  1. No test file other than the guard names `PIL` or a `PIL` submodule in
     a string literal -- settled by the guard's scan test.
  2. With the stubs gone, the 27 files fail no test that passes on the main
     branch -- settled by running the same files in the same order on both
     and comparing the failing names.
  3. `tests/test_invoice_pdf.py` collects and passes with a plain pypdf
     import, alone and after the files that used to stub `PIL` -- settled
     by the runs under Verification.
  4. The guard fails on a file that stubs `PIL` -- settled by its own
     negative test and by running the scan on the main branch's copy of one
     of the 27 files.
- Reachability proof: pytest imports every file under `tests` during
  collection, and the unit gate runs the whole directory in one process.
- Affected surfaces: test files only. No runtime module changes.
- Risk areas: a test that silently relied on `PIL` being a mock; a guard
  that flags unrelated strings or misses a stub shape.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

The guard is a deny rule over string literals in test files.

- Must match: the exact literal `PIL`, and any literal starting with
  `PIL.`, wherever it appears (a loop list, a dict key, a subscript).
- Must not match: literals that only contain those letters (`PILOT`,
  `_AUTOPILOT_DISABLED`), comments, and real import statements.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `plans/PR-Test-PIL-Stub-Isolation.md`
- `tests/test_accounts_in_motion.py`
- `tests/test_archetype_propagation.py`
- `tests/test_b2b_battle_card_governance.py`
- `tests/test_b2b_churn_mcp.py`
- `tests/test_b2b_contract_expansion.py`
- `tests/test_b2b_dashboard_accounts_in_motion.py`
- `tests/test_b2b_dashboard_webhooks.py`
- `tests/test_b2b_intelligence_validation.py`
- `tests/test_b2b_keyword_signal.py`
- `tests/test_b2b_pool_compression.py`
- `tests/test_b2b_pool_report_helpers.py`
- `tests/test_b2b_report_migration.py`
- `tests/test_b2b_signals_mcp_inputs.py`
- `tests/test_b2b_source_impact.py`
- `tests/test_b2b_synthesis_reader.py`
- `tests/test_b2b_webhook_dispatcher.py`
- `tests/test_battle_card_reasoning_adapter.py`
- `tests/test_challenger_brief.py`
- `tests/test_cleanup_accounts_in_motion_pollution.py`
- `tests/test_consumer_rewiring.py`
- `tests/test_g2_parser.py`
- `tests/test_getapp_parser.py`
- `tests/test_invoice_pdf.py`
- `tests/test_mcp_servers.py`
- `tests/test_no_pil_module_stub.py`
- `tests/test_scraping_browser.py`
- `tests/test_structured_review_parser_supplements.py`
- `tests/test_trustpilot_parser.py`
- `tests/test_twitter_parser.py`

## Mechanism

The stub lists are loops of the form "for each name, set a mock in
`sys.modules` if nothing is there yet". Removing the two names leaves
`PIL` unset, so the first real import loads Pillow.

The guard parses each test file with `ast` and reports every string
constant that is `PIL` or starts with `PIL.`, with its line number. A
second test asserts that nothing under `PIL` in the running process is a
mock, which catches a stub built without a literal when the whole suite runs
in one process.

## Intentional

- **Only `PIL` is removed from the lists.** The other entries (numpy,
  torch, asyncpg, httpx and more) are the same pattern, but several name
  packages the code does import, so each needs its own check that the tests
  still pass against the real package. See Deferred.
- **The guard reads source, with a process check beside it.** A source scan
  names the file and line and works when one file is run alone. The process
  check only bites in a full run but does not depend on how the stub was
  written.
- **The import helper is removed, not kept as a second defence.** With no
  stub in the tree and a guard against a new one, it would be code that can
  never run its interesting branch.
- **The unit-gate baseline is not edited.** No test named in it is touched.

## Deferred

- The same import-time stubbing for other installed packages in these and
  other test files. Follow-up slice: list each stubbed name, drop the ones no
  code imports, and move the rest to fixtures that undo themselves.

Parked hardening: none.

## Verification

- The 27 files, `tests/test_invoice_pdf.py` and the guard in one process on
  this branch: 1183 passed, 12 failed.
- The 27 files in the same order on the main branch: 1086 passed, 17 failed.
  Comparing failing names for the 27 files on both: nothing fails on this
  branch that passes on main.
- `tests/test_no_pil_module_stub.py` with `tests/test_invoice_pdf.py`:
  92 passed.
- The guard's scan on the main branch's `tests/test_b2b_churn_mcp.py`
  reports line 15 twice (`PIL`, `PIL.Image`).
- Full collection on this branch: 26503 tests collected, 2 collection errors
  (`tests/test_b2b_phase4_causality_gate.py`,
  `tests/test_competitive_intelligence.py`), the same two as before this
  change.
- ASCII check on Python files: passed.
- Not run locally: the full unit suite. The unit gate runs it.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Test-PIL-Stub-Isolation.md` | 200 |
| `tests/test_accounts_in_motion.py` | 2 |
| `tests/test_archetype_propagation.py` | 2 |
| `tests/test_b2b_battle_card_governance.py` | 2 |
| `tests/test_b2b_churn_mcp.py` | 1 |
| `tests/test_b2b_contract_expansion.py` | 2 |
| `tests/test_b2b_dashboard_accounts_in_motion.py` | 2 |
| `tests/test_b2b_dashboard_webhooks.py` | 2 |
| `tests/test_b2b_intelligence_validation.py` | 2 |
| `tests/test_b2b_keyword_signal.py` | 2 |
| `tests/test_b2b_pool_compression.py` | 2 |
| `tests/test_b2b_pool_report_helpers.py` | 2 |
| `tests/test_b2b_report_migration.py` | 2 |
| `tests/test_b2b_signals_mcp_inputs.py` | 1 |
| `tests/test_b2b_source_impact.py` | 2 |
| `tests/test_b2b_synthesis_reader.py` | 2 |
| `tests/test_b2b_webhook_dispatcher.py` | 2 |
| `tests/test_battle_card_reasoning_adapter.py` | 2 |
| `tests/test_challenger_brief.py` | 2 |
| `tests/test_cleanup_accounts_in_motion_pollution.py` | 2 |
| `tests/test_consumer_rewiring.py` | 2 |
| `tests/test_g2_parser.py` | 2 |
| `tests/test_getapp_parser.py` | 2 |
| `tests/test_invoice_pdf.py` | 57 |
| `tests/test_mcp_servers.py` | 1 |
| `tests/test_no_pil_module_stub.py` | 65 |
| `tests/test_scraping_browser.py` | 2 |
| `tests/test_structured_review_parser_supplements.py` | 2 |
| `tests/test_trustpilot_parser.py` | 2 |
| `tests/test_twitter_parser.py` | 2 |
| **Total** | **373** |
