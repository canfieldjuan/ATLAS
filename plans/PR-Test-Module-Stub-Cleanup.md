# PR-Test-Module-Stub-Cleanup

## Why this slice exists

#2593 removed the `PIL` mocks that test files left in `sys.modules` and
deferred the same pattern for other packages. A survey of that pattern found
69 stubbed names in 75 test files. This slice removes the ones that are dead:

- `asyncpg` and `asyncpg.exceptions`, stubbed in 51 files. `tests/conftest.py`
  imports the real driver before any test file is collected, so each stub is
  a `setdefault` that does nothing, or an `if "asyncpg" not in sys.modules`
  block that never runs.
- `httpx`, `httpx_sse`, `sse_starlette`, `anyio`, `uvicorn`, `starlette` and
  `pydantic_settings`, stubbed in 4 files. The same conftest imports the real
  MCP SDK, which loads all of them.
- `accelerate` and `bitsandbytes`, stubbed in 24 files. No code outside
  `tests` imports them.
- `pytrends`, stubbed in the same files. One task,
  `atlas_brain/autonomous/tasks/b2b_keyword_signal.py`, imports it through
  `importlib` when it runs. Five of that task's tests already patch it with
  `patch.dict`; one relied on the process-wide stub and now patches it too.

A dead stub tells the reader a fake is in play when the code under test runs
against the real package, and 36 files carry a six-line mock-building block
for it. Introducing condition: the lists were copied between test files, and
conftest later made part of each list inert without the lists being trimmed.

### Problem-derived contract

- Root cause: test files write module mocks into process-wide state at import
  time, and nothing checks those lists against what is already loaded or
  against what the code imports.
- Correct fix must touch/change: every test file that stubs one of the dead
  names, so none does; imports left unused by that removal; and a check that
  fails when a test file stubs one of those names again.
- Must not change: any stub that is live in a full run (see Deferred); any
  test body; `tests/conftest.py`; any file outside `tests` and `plans`; the
  unit-gate baseline.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 58

1. The dead names are removed from the stub lists, `setdefault` calls and
   `if ... not in sys.modules` blocks of 56 test files, with the mock objects
   built only for them and the imports only they used.
   `test_skip_when_no_vendors` in `tests/test_b2b_keyword_signal.py` gains
   the scoped `pytrends` patch its neighbours use.
2. `tests/test_no_dead_module_stubs.py` is added: a source scan over every
   test file, and tests of the scan on stubbing and non-stubbing sources.

### Review Contract

- Acceptance criteria:
  1. No test file writes one of the dead names into `sys.modules` outside a
     `patch.dict` block -- settled by the guard's scan test.
  2. The 56 files fail no test that passes on `origin/main` -- settled by
     running the same files in the same order on both and comparing the
     failing names.
  3. The guard reports the stubs this slice removes -- settled by its own
     tests and by running the scan on `origin/main` copies of three files.
- Reachability proof: pytest imports every file under `tests` during
  collection, after `tests/conftest.py`.
- Affected surfaces: test files only. No runtime module changes.
- Risk areas: an environment where a removed name is not installed; a guard
  that flags scoped patches or misses a stub shape.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

The guard is a deny rule over module names written into `sys.modules`.

- Must match: a dead name, or a submodule of one, in a `for` loop that calls
  `sys.modules.setdefault` or assigns `sys.modules[...]` (list written inline
  or bound to a name, checked against every value bound to that name in the
  file), in a direct `sys.modules.setdefault(...)` call, and in
  a direct `sys.modules[...] = ...` assignment.
- Must not match: `patch.dict(sys.modules, {...})`, `patch("httpx...")`,
  `sys.modules.get` and `.pop`, loops that do not touch `sys.modules`, names
  that only start with the same letters (`asyncpg_helpers`, `httpx2`), and
  other packages (`torch`, `cv2`).

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `plans/PR-Test-Module-Stub-Cleanup.md`
- `tests/test_accounts_in_motion.py`
- `tests/test_archetype_propagation.py`
- `tests/test_b2b_battle_card_governance.py`
- `tests/test_b2b_blog_post_generation_quote_gate.py`
- `tests/test_b2b_churn_mcp.py`
- `tests/test_b2b_contract_expansion.py`
- `tests/test_b2b_dashboard_accounts_in_motion.py`
- `tests/test_b2b_dashboard_webhooks.py`
- `tests/test_b2b_enrichment_contract.py`
- `tests/test_b2b_gap_fixes.py`
- `tests/test_b2b_intelligence_validation.py`
- `tests/test_b2b_keyword_signal.py`
- `tests/test_b2b_pool_compression.py`
- `tests/test_b2b_pool_report_helpers.py`
- `tests/test_b2b_report_migration.py`
- `tests/test_b2b_shared_producer_contract.py`
- `tests/test_b2b_signals_mcp_inputs.py`
- `tests/test_b2b_source_impact.py`
- `tests/test_b2b_synthesis_reader.py`
- `tests/test_b2b_vendor_briefing_pain_label.py`
- `tests/test_b2b_vendor_briefing_quote_gate.py`
- `tests/test_b2b_webhook_dispatcher.py`
- `tests/test_b2b_win_loss.py`
- `tests/test_backfill_cross_source_review_dedup.py`
- `tests/test_backfill_derived_fields.py`
- `tests/test_backfill_g2_reviewer_company_cleanup.py`
- `tests/test_backfill_low_substance_enriched_reviews.py`
- `tests/test_backfill_trustpilot_jsonld_company_cleanup.py`
- `tests/test_battle_card_reasoning_adapter.py`
- `tests/test_calendar_import_rerun.py`
- `tests/test_campaign_webhooks.py`
- `tests/test_captcha_solver.py`
- `tests/test_challenger_brief.py`
- `tests/test_challenger_target_discovery.py`
- `tests/test_cleanup_accounts_in_motion_pollution.py`
- `tests/test_consumer_rewiring.py`
- `tests/test_crm_read_scoping.py`
- `tests/test_eom_lead_ingress.py`
- `tests/test_g2_parser.py`
- `tests/test_getapp_parser.py`
- `tests/test_leads_intake.py`
- `tests/test_mcp_servers.py`
- `tests/test_no_dead_module_stubs.py`
- `tests/test_plan_parser_upgrade_rescrape_targets.py`
- `tests/test_proactive_actions.py`
- `tests/test_scrape_eligibility.py`
- `tests/test_scrape_incremental.py`
- `tests/test_scraping_browser.py`
- `tests/test_scraping_wiring.py`
- `tests/test_settings_auth.py`
- `tests/test_structured_review_parser_supplements.py`
- `tests/test_tenant_stamping.py`
- `tests/test_tier2_model_ab.py`
- `tests/test_trustpilot_parser.py`
- `tests/test_twitter_parser.py`
- `tests/test_vendor_onboarding_scrape.py`
- `tests/test_vendor_target_selection.py`

## Mechanism

The stub lists are loops of the form "for each name, set a mock in
`sys.modules` if nothing is there yet". For every removed name something is
already there (the real module) or nothing reads the entry, so the loop body
for that name had no effect on any test.

The guard parses each test file with `ast`, collects the string constants a
file writes into `sys.modules` by loop, `setdefault` call or subscript
assignment, and reports those whose top-level package is in its dead set.

## Intentional

- **Environments without `asyncpg` or the MCP SDK lose the fallback.** Both
  are pinned in `requirements.txt`, which the unit gate installs, and
  `uvicorn`, `httpx` and `pydantic-settings` are pinned there too. The
  fallback mocks also gave such an environment a different test subject from
  CI.
- **The guard names a closed set, not "anything already loaded".** What is
  loaded depends on the environment; a source scan with a fixed list gives
  the same answer everywhere and names the file and line.
- **`patch.dict(sys.modules, ...)` is the allowed shape.** Tests that reach
  the `pytrends` import patch it that way; the entry is removed when the
  block exits.
- **A looped name is checked against every value bound to it anywhere in the
  file**, not the one in scope at the loop. That over-reports rather than
  resolving scope, which is the safe side for a deny rule.
- **The `mcp` stubs stay** although conftest makes them inert when the SDK is
  installed: eight files build a stand-in `FastMCP` class around them, which
  is a larger change than deleting list entries.

## Deferred

- Stubs that are live in a full run: `torch`, `torchaudio`, `transformers`,
  `nemo`, `cv2`, `sounddevice`, `soundfile`, `llama_cpp`,
  `sentence_transformers`, `playwright`, `playwright_stealth`, `curl_cffi`,
  and `dateparser`, whose state depends on collection order. Follow-up slice:
  one place in conftest that decides, per name, real or fake for the whole
  run.
- The `mcp` stand-ins and the stubs of internal `atlas_brain` and script
  modules.

Parked hardening: none.

## Verification

- The 56 files and the guard in one process on this branch: 1986 passed,
  12 failed. On a tree equal to `origin/main` the 56 files give 1982 passed,
  12 failed. Comparing failing names: none new on this branch.
- The same run with `pytrends` made unimportable: 1986 passed, 12 failed, the
  same failing names.
- `test_skip_when_no_vendors` as it stood before the scoped patch, with
  `pytrends` unimportable: fails. With the patch: the file passes.
- `tests/test_no_dead_module_stubs.py` with `tests/test_no_pil_module_stub.py`:
  7 passed.
- The guard's scan on `origin/main` copies: `tests/test_b2b_churn_mcp.py`
  reports nine names on line 14; `tests/test_b2b_win_loss.py` reports lines
  13 and 14; `tests/test_backfill_low_substance_enriched_reviews.py` reports
  lines 17 and 18.
- Full collection on this branch: 26507 tests collected, 2 collection errors
  (`tests/test_b2b_phase4_causality_gate.py`,
  `tests/test_competitive_intelligence.py`), the same two as before.
- ASCII check on Python files: passed.
- Not run locally: the full unit suite. The unit gate runs it.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Test-Module-Stub-Cleanup.md` | 277 |
| `tests/test_accounts_in_motion.py` | 10 |
| `tests/test_archetype_propagation.py` | 10 |
| `tests/test_b2b_battle_card_governance.py` | 13 |
| `tests/test_b2b_blog_post_generation_quote_gate.py` | 10 |
| `tests/test_b2b_churn_mcp.py` | 6 |
| `tests/test_b2b_contract_expansion.py` | 10 |
| `tests/test_b2b_dashboard_accounts_in_motion.py` | 10 |
| `tests/test_b2b_dashboard_webhooks.py` | 14 |
| `tests/test_b2b_enrichment_contract.py` | 10 |
| `tests/test_b2b_gap_fixes.py` | 8 |
| `tests/test_b2b_intelligence_validation.py` | 10 |
| `tests/test_b2b_keyword_signal.py` | 11 |
| `tests/test_b2b_pool_compression.py` | 10 |
| `tests/test_b2b_pool_report_helpers.py` | 10 |
| `tests/test_b2b_report_migration.py` | 10 |
| `tests/test_b2b_shared_producer_contract.py` | 9 |
| `tests/test_b2b_signals_mcp_inputs.py` | 4 |
| `tests/test_b2b_source_impact.py` | 16 |
| `tests/test_b2b_synthesis_reader.py` | 10 |
| `tests/test_b2b_vendor_briefing_pain_label.py` | 10 |
| `tests/test_b2b_vendor_briefing_quote_gate.py` | 7 |
| `tests/test_b2b_webhook_dispatcher.py` | 4 |
| `tests/test_b2b_win_loss.py` | 8 |
| `tests/test_backfill_cross_source_review_dedup.py` | 3 |
| `tests/test_backfill_derived_fields.py` | 3 |
| `tests/test_backfill_g2_reviewer_company_cleanup.py` | 8 |
| `tests/test_backfill_low_substance_enriched_reviews.py` | 13 |
| `tests/test_backfill_trustpilot_jsonld_company_cleanup.py` | 9 |
| `tests/test_battle_card_reasoning_adapter.py` | 10 |
| `tests/test_calendar_import_rerun.py` | 11 |
| `tests/test_campaign_webhooks.py` | 9 |
| `tests/test_captcha_solver.py` | 6 |
| `tests/test_challenger_brief.py` | 13 |
| `tests/test_challenger_target_discovery.py` | 8 |
| `tests/test_cleanup_accounts_in_motion_pollution.py` | 10 |
| `tests/test_consumer_rewiring.py` | 10 |
| `tests/test_crm_read_scoping.py` | 7 |
| `tests/test_eom_lead_ingress.py` | 7 |
| `tests/test_g2_parser.py` | 3 |
| `tests/test_getapp_parser.py` | 3 |
| `tests/test_leads_intake.py` | 7 |
| `tests/test_mcp_servers.py` | 1 |
| `tests/test_no_dead_module_stubs.py` | 173 |
| `tests/test_plan_parser_upgrade_rescrape_targets.py` | 8 |
| `tests/test_proactive_actions.py` | 9 |
| `tests/test_scrape_eligibility.py` | 8 |
| `tests/test_scrape_incremental.py` | 8 |
| `tests/test_scraping_browser.py` | 3 |
| `tests/test_scraping_wiring.py` | 8 |
| `tests/test_settings_auth.py` | 8 |
| `tests/test_structured_review_parser_supplements.py` | 2 |
| `tests/test_tenant_stamping.py` | 7 |
| `tests/test_tier2_model_ab.py` | 8 |
| `tests/test_trustpilot_parser.py` | 3 |
| `tests/test_twitter_parser.py` | 2 |
| `tests/test_vendor_onboarding_scrape.py` | 8 |
| `tests/test_vendor_target_selection.py` | 8 |
| **Total** | **901** |
