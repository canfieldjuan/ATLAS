# PR-Test-MCP-Stub-Removal

## Why this slice exists

#2594 and #2595 moved the real-or-fake decision for third-party modules out
of test files and deferred the `mcp` stand-ins. Eight test files still build
a stand-in `FastMCP` class and pass it, with `MagicMock` objects for `mcp`
and `mcp.server`, to `sys.modules.setdefault` at import time. One of them,
`tests/test_mcp_content_ops_marketer_verify.py`, also builds stand-ins for
four more SDK modules (`mcp.server.auth.provider`, `mcp.server.auth.settings`,
`mcp.server.transport_security`, `mcp.shared.auth`).

None of that takes effect. `tests/conftest.py` imports the real MCP SDK
before any test file is collected, so every one of those names is already in
`sys.modules` and `setdefault` keeps the real module. The SDK is pinned in
`requirements.txt`, which the unit gate installs. The stand-ins are about 220
lines that describe a test double the tests never run against, and two
helpers in the marketer-verify file carry a branch for a stub that is never
loaded.

### Problem-derived contract

- Root cause: test files keep per-file stand-ins for a package that conftest
  already loads for real, so the stand-ins are dead and misstate what the
  tests exercise.
- Correct fix must touch/change: the eight test files, to delete the
  stand-ins and the stub branch of the two helpers; the guard test, so `mcp`
  cannot be stubbed in a test file again and so the run fails if the SDK
  modules are not the real ones; the conftest comment that describes the
  stand-ins as present.
- Must not change: any test body or assertion; which module any test runs
  against (the real SDK, before and after); the stubs of internal
  `atlas_brain`, `extracted_llm_infrastructure` and script modules (see
  Deferred); any file outside `tests` and `plans`.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 11

1. The `mcp` stand-ins are removed from eight test files: the `_MockFastMCP`
   class, the stand-in module objects, the `setdefault` lines and one loop,
   and in the marketer-verify file the seven classes built only for them.
2. In `tests/test_mcp_content_ops_marketer_verify.py`, `_TokenError` is
   imported from the SDK and `_lifespan_passed_to` reads the SDK's low-level
   server directly.
3. `tests/test_no_dead_module_stubs.py` adds `mcp` to the always-real set and
   checks at run time that eight MCP module names are installed modules.
4. The comment in `tests/conftest.py` says the stand-ins are gone.

### Review Contract

- Acceptance criteria:
  1. The eight files give the same results as on `origin/main`, together and
     each in its own process -- settled by running both.
  2. No test file writes an `mcp` name into `sys.modules` outside a
     `patch.dict` block -- settled by the guard's scan test.
  3. The MCP modules the stand-ins covered are the installed ones when tests
     run -- settled by the guard's run-time test.
- Reachability proof: pytest imports `tests/conftest.py`, and with it the
  SDK, before it collects any file under `tests`, for any selection of files.
- Affected surfaces: test files only. No runtime module changes.
- Risk areas: an environment without the MCP SDK. There the eight files now
  fail at import with `ModuleNotFoundError` where before they ran against the
  stand-in; see Intentional.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

The guard is a deny rule over module names written into `sys.modules`.

- Newly matched: `mcp` and its submodules, in the stub shapes the guard
  already reads.
- Still not matched: `patch.dict(sys.modules, {...})`, `sys.modules.get` and
  `.pop`, loops that do not touch `sys.modules`, names that only start with
  the same letters (`mcp_helpers`), and internal module stubs.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `plans/PR-Test-MCP-Stub-Removal.md`
- `tests/conftest.py`
- `tests/test_b2b_churn_mcp.py`
- `tests/test_b2b_evidence_mcp.py`
- `tests/test_b2b_products_mcp.py`
- `tests/test_b2b_scrape_targets_mcp_inputs.py`
- `tests/test_b2b_signals_mcp_inputs.py`
- `tests/test_b2b_source_impact.py`
- `tests/test_b2b_vendor_registry_mcp.py`
- `tests/test_mcp_content_ops_marketer_verify.py`
- `tests/test_no_dead_module_stubs.py`

## Mechanism

Deletion. Each stand-in reached `sys.modules` only through `setdefault`, and
conftest has already imported `mcp.server.fastmcp`,
`mcp.server.fastmcp.exceptions` and `mcp.server.auth.provider`, which bring
the other stubbed names with them. With the stand-ins gone the files import
the modules under test the same way as before.

The guard gains `mcp` in `ALWAYS_REAL`, which forbids the stub shapes for it,
and a `REAL_BEFORE_COLLECTION` tuple: each name must be in `sys.modules`, not
a mock, and have a `__file__`.

## Intentional

- **No fallback for an environment without the SDK.** The stand-ins were
  that fallback. The modules under test import the SDK, `requirements.txt`
  pins it and the unit gate installs it, so a missing SDK is a broken
  environment; a clear import error there is better than tests passing
  against a hand-written double that lacks `exceptions`, `auth` and
  `custom_route`.
- **`_OAuthRecord` stays** in the marketer-verify file. Test bodies build
  request objects with it.
- **conftest keeps its `try`/`except ModuleNotFoundError` around the SDK
  import**, the same as for `asyncpg`, so tests that do not touch MCP still
  run in a stripped environment.

## Deferred

- The stubs of internal `atlas_brain`, `extracted_llm_infrastructure` and
  script modules.
- `tests/test_memory_quality.py::TestRepetitionDetection` and
  `tests/test_voice_omni.py` import a faked package for real use. Follow-up:
  mark them as needing the real package (or a live service) so they are
  skipped in the unit suite, and drop the baseline entry.

Parked hardening: none.

## Verification

- The eight files in one process: 171 passed on `origin/main` before the
  edit and 171 passed after it.
- The eight files, each in its own process: all pass.
- `tests/test_no_dead_module_stubs.py` with `tests/test_no_pil_module_stub.py`:
  9 passed.
- Full collection: the same two collection errors as on `origin/main`
  (`tests/test_b2b_phase4_causality_gate.py`,
  `tests/test_competitive_intelligence.py`).
- No new unused-import or undefined-name lint findings in the eight files.
- ASCII check on Python files: passed.
- The full unit suite was not re-run: the removed lines were no-ops and no
  other file imports from the eight.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Test-MCP-Stub-Removal.md` | 154 |
| `tests/conftest.py` | 11 |
| `tests/test_b2b_churn_mcp.py` | 28 |
| `tests/test_b2b_evidence_mcp.py` | 21 |
| `tests/test_b2b_products_mcp.py` | 20 |
| `tests/test_b2b_scrape_targets_mcp_inputs.py` | 26 |
| `tests/test_b2b_signals_mcp_inputs.py` | 23 |
| `tests/test_b2b_source_impact.py` | 23 |
| `tests/test_b2b_vendor_registry_mcp.py` | 22 |
| `tests/test_mcp_content_ops_marketer_verify.py` | 100 |
| `tests/test_no_dead_module_stubs.py` | 37 |
| **Total** | **465** |
