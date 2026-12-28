# PR-Test-Heavy-Module-Stub-Registry

## Why this slice exists

#2594 removed the dead `sys.modules` stubs from test files and deferred the
live ones: 28 test files each install a `MagicMock` for GPU, audio, browser
and scraping packages with `sys.modules.setdefault` at import time. Because
`setdefault` keeps whatever is already there, the first of those files to be
collected decides, for every other test in the process, whether each package
is real or fake.

A probe over a full collection on `origin/main` shows the result:

- `torch`, `torchaudio`, `transformers`, `cv2`, `sounddevice`, `soundfile`,
  the three `nemo.collections` names, `curl_cffi`, `curl_cffi.requests`,
  `playwright`, `playwright.async_api` and `playwright_stealth` are fakes for
  the whole run, installed by `tests/test_accounts_in_motion.py`, the first
  file collected that stubs them.
- `llama_cpp` and `sentence_transformers` become fakes when
  `tests/test_b2b_churn_mcp.py` is collected.
- `numpy` and `dateparser` are real: a file collected earlier imported them,
  so the 27 `numpy` and 4 `dateparser` stubs do nothing.

That holds only for the full suite in its default order. The unit gate
usually runs a selected subset of files (`scripts/select_impacted_tests.py`),
and a developer runs one file; there the answer depends on which files are in
the selection. A test can run against real `cv2` in one job and a `MagicMock`
in the next.

### Problem-derived contract

- Root cause: the real-or-fake decision for a third-party module is made by
  whichever test file is collected first, as a side effect of importing it.
- Correct fix must touch/change: `tests/conftest.py`, so the decision is made
  once before collection, for every selection of files; the 28 test files, so
  none of them makes it; and the guard test, so no file starts making it
  again.
- Must not change: which modules are real and which are fake in a full run on
  `origin/main`; any test body; the `mcp` stand-ins and internal-module stubs
  (see Deferred); any file outside `tests` and `plans`; the unit-gate
  baseline.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 31

1. `tests/conftest.py` imports the real `numpy` and `dateparser`, then
   assigns a `MagicMock` to each of 16 names listed in `FAKED_FOR_THE_RUN`.
2. The loops and `setdefault` lines that stubbed those names are removed from
   28 test files, with the stand-in objects built only for them, the comments
   that introduced them and the imports only they used.
3. `tests/test_no_dead_module_stubs.py` forbids those names in test files,
   allows them only in `tests/conftest.py`, and checks at run time that each
   listed name is a mock and that `numpy`, `dateparser`, `asyncpg`, `httpx`
   and `starlette` are not.

### Review Contract

- Acceptance criteria:
  1. In a full collection every name in `FAKED_FOR_THE_RUN` is a mock and
     `numpy` and `dateparser` are real before the first test file is
     collected -- settled by the collection probe and by the guard's run-time
     test.
  2. The full unit suite fails no test that passes on `origin/main` --
     settled by running it on both trees and comparing failing names.
  3. Each of the 28 files, run alone, gives the same result as on
     `origin/main` -- settled by running each in its own process on both
     trees.
  4. No test file writes one of these names into `sys.modules` outside a
     `patch.dict` block -- settled by the guard's scan test.
- Reachability proof: pytest imports `tests/conftest.py` before it collects
  any file under `tests`, for any selection of files.
- Affected surfaces: test files only. No runtime module changes.
- Risk areas: a test outside the 28 files that passes only when one of these
  packages is real; a pytest plugin that imports one of them before conftest.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

The guard is a deny rule over module names written into `sys.modules`.

- Newly matched: `numpy`, `dateparser` and every package in
  `FAKED_FOR_THE_RUN` (`torch`, `torchaudio`, `transformers`,
  `sentence_transformers`, `llama_cpp`, `cv2`, `sounddevice`, `soundfile`,
  `nemo`, `curl_cffi`, `playwright`, `playwright_stealth`) and their
  submodules, in the stub shapes the guard already reads.
- Allowed: the names in `FAKED_FOR_THE_RUN`, in `tests/conftest.py` only. Any
  other forbidden name written there is still reported.
- Still not matched: `patch.dict(sys.modules, {...})`, `sys.modules.get` and
  `.pop`, loops that do not touch `sys.modules`, names that only start with
  the same letters (`torchvision`, `httpx2`), and the `mcp` and internal
  module stubs.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `plans/PR-Test-Heavy-Module-Stub-Registry.md`
- `tests/conftest.py`
- `tests/test_accounts_in_motion.py`
- `tests/test_archetype_propagation.py`
- `tests/test_b2b_battle_card_governance.py`
- `tests/test_b2b_churn_mcp.py`
- `tests/test_b2b_contract_expansion.py`
- `tests/test_b2b_dashboard_accounts_in_motion.py`
- `tests/test_b2b_dashboard_webhooks.py`
- `tests/test_b2b_gap_fixes.py`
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
- `tests/test_mcp_servers.py`
- `tests/test_no_dead_module_stubs.py`
- `tests/test_scraping_browser.py`
- `tests/test_structured_review_parser_supplements.py`
- `tests/test_trustpilot_parser.py`
- `tests/test_twitter_parser.py`

## Mechanism

`tests/conftest.py` is imported before any test file, whatever files are
selected. It already imports the real `asyncpg` and MCP SDK there for the
same reason. This slice adds the real `numpy` and `dateparser` imports and a
loop that assigns `sys.modules[name] = MagicMock(name=name)` for each listed
name. It assigns and does not use `setdefault`, so the result does not depend
on what an earlier import left behind.

With the decision made there, the per-file loops are removed. The guard reads
the list from `tests.conftest`, so the list exists in one place.

## Intentional

- **The fakes are installed even where the real package is installed.** That
  is what a full run on `origin/main` already does, and it is what makes a
  one-file run and a selected run agree with the full suite. Importing the
  real packages instead would load `torch` and `transformers` in every test
  process and needs `nemo`, which `requirements.txt` does not install.
- **`numpy` and `dateparser` are real.** Test files import `numpy`
  directly and the code under test computes with both; a mock would change
  results. Both are pinned in `requirements.txt`.
- **`llama_cpp` and `sentence_transformers` are fake from the start of
  collection**, where before they became fake part-way through it. No test
  file imports either at module level, and tests run after collection ends,
  so by then both were already fake.
- **One shared plain `MagicMock` per name.** Two files built stand-ins with
  extra attributes (`curl_cffi.requests.AsyncSession`, one object for both
  `playwright` names); in a full run their `setdefault` calls never took
  effect, so tests already pass against the plain mock.
- **`TestRepetitionDetection::test_exact_repeat_detected` in
  `tests/test_memory_quality.py` keeps failing.** It needs the real
  `sentence_transformers` model. In a full run it already meets the fake and
  fails, and `tests/unit_gate_baseline.txt` lists it. Run alone it used to
  load the real model and pass; now it fails there too, the same as in CI.
- **A test that needs other behaviour patches in scope.**
  `patch.dict(sys.modules, ...)` restores the shared fake when it exits.

## Deferred

- The `mcp` stand-ins: eight files build a stand-in `FastMCP` class around
  stubs that conftest makes inert when the SDK is installed.
- The stubs of internal `atlas_brain`, `extracted_llm_infrastructure` and
  script modules.
- `tests/test_memory_quality.py::TestRepetitionDetection` and
  `tests/test_voice_omni.py` import a faked package for real use. Follow-up:
  mark them as needing the real package (or a live service) so they are
  skipped in the unit suite, and drop the baseline entry.

Parked hardening: none.

## Verification

- Collection probe on this branch: every name in `FAKED_FOR_THE_RUN` is a
  mock, and `numpy` and `dateparser` are real, before the first test file is
  collected. On `origin/main` the same names end collection in the same
  state, decided by `tests/test_accounts_in_motion.py`,
  `tests/test_b2b_churn_mcp.py` and earlier imports.
- The 28 files in one process: 1094 passed, 12 failed on this branch and on a
  tree equal to `origin/main`; no failing name differs.
- The 28 files, each in its own process, on both trees: identical pass and
  fail counts and failing names for every file.
- `tests/test_no_dead_module_stubs.py` with `tests/test_no_pil_module_stub.py`:
  9 passed.
- Full collection on this branch: 26509 tests collected, 2 collection errors
  (`tests/test_b2b_phase4_causality_gate.py`,
  `tests/test_competitive_intelligence.py`), the same two as on `origin/main`.
- ASCII check on Python files: passed.
- Full unit suite (`-m "not integration and not e2e"`, database port
  closed): 120 failed, 25189 passed, 2 errors on this branch; 120 failed,
  25187 passed, 2 errors on a tree equal to `origin/main`. The failing and
  erroring names are the same on both; the two extra passes are the guard's
  new tests.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Test-Heavy-Module-Stub-Registry.md` | 211 |
| `tests/conftest.py` | 39 |
| `tests/test_accounts_in_motion.py` | 15 |
| `tests/test_archetype_propagation.py` | 17 |
| `tests/test_b2b_battle_card_governance.py` | 14 |
| `tests/test_b2b_churn_mcp.py` | 16 |
| `tests/test_b2b_contract_expansion.py` | 15 |
| `tests/test_b2b_dashboard_accounts_in_motion.py` | 17 |
| `tests/test_b2b_dashboard_webhooks.py` | 17 |
| `tests/test_b2b_gap_fixes.py` | 14 |
| `tests/test_b2b_intelligence_validation.py` | 17 |
| `tests/test_b2b_keyword_signal.py` | 17 |
| `tests/test_b2b_pool_compression.py` | 15 |
| `tests/test_b2b_pool_report_helpers.py` | 16 |
| `tests/test_b2b_report_migration.py` | 15 |
| `tests/test_b2b_signals_mcp_inputs.py` | 12 |
| `tests/test_b2b_source_impact.py` | 18 |
| `tests/test_b2b_synthesis_reader.py` | 19 |
| `tests/test_b2b_webhook_dispatcher.py` | 16 |
| `tests/test_battle_card_reasoning_adapter.py` | 15 |
| `tests/test_challenger_brief.py` | 13 |
| `tests/test_cleanup_accounts_in_motion_pollution.py` | 11 |
| `tests/test_consumer_rewiring.py` | 16 |
| `tests/test_g2_parser.py` | 15 |
| `tests/test_getapp_parser.py` | 9 |
| `tests/test_mcp_servers.py` | 20 |
| `tests/test_no_dead_module_stubs.py` | 72 |
| `tests/test_scraping_browser.py` | 20 |
| `tests/test_structured_review_parser_supplements.py` | 14 |
| `tests/test_trustpilot_parser.py` | 8 |
| `tests/test_twitter_parser.py` | 9 |
| **Total** | **742** |
