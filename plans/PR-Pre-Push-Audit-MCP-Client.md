# PR-Pre-Push-Audit-MCP-Client

## Why this slice exists

`pre-push-audit` has failed on `main` since a798b1964 (#2583) and on every PR
opened after it. The failure is one test,
`tests/test_eval_local_mcp_models.py::test_call_mcp_tool_runs_against_the_installed_mcp_client`,
which raises `ModuleNotFoundError: No module named 'mcp'`. #2583 added that
test on purpose: it drives the real MCP client, because a fake session could
not see the float-timeout defect it guards. The file is enrolled in the
`PR-review tooling unit tests` step of `.github/workflows/pre_push_audit.yml`,
and that step installs only `pytest pytest-asyncio pyyaml jsonschema httpx`.

Introducing commit: a798b1964 (#2583, this lane). Reproduced locally in a
clean Python 3.11 venv with exactly the step's packages: 1 failed, 102 passed
on the eval file; with `mcp==1.28.1` added, 103 passed.

### Problem-derived contract

- Root cause: the tooling-test step's install list does not include a package
  that an enrolled test needs. The test is correct (it must use the real
  client), so the gap is in the step's environment, not in the test.
- Correct fix must touch/change: the install line of both
  `PR-review tooling unit tests` steps (the `pull_request_target` job and the
  `push` job run the same list), so that they install `mcp` at the version the
  app pins in `requirements.txt`; and a test that fails if either step loses
  that install.
- Must not change: the test itself (skipping it when `mcp` is absent would
  hide the defect class it exists for), the enrolled test list, the
  trusted-base split of the `pull_request_target` job, any other workflow, or
  `requirements.txt`.

## Scope (this PR)

Ownership lane: dev-workflow/process-gate-enrollment
Slice phase: Workflow/process

1. Both `PR-review tooling unit tests` steps read the `mcp==` pin from
   `requirements.txt` and install it with the other tooling packages.
2. `tests/test_pre_push_audit_workflow.py` gains a test that both steps
   install that pin and that `requirements.txt` has exactly one `mcp==` line.

### Review Contract

- Acceptance criteria:
  1. Both tooling-test steps install the `requirements.txt` `mcp` pin --
     settled by
     `tests/test_pre_push_audit_workflow.py::test_pre_push_audit_workflow_installs_the_app_mcp_pin_for_the_eval_harness`,
     which fails on the `origin/main` workflow and on a copy with the pin
     removed from one job only (both runs recorded under Verification).
  2. The step as written passes in a clean environment -- settled by running
     the `pre-push-audit-main` step's `run` block with `bash -e` in a fresh
     Python 3.11 venv: 1100 passed, `mcp 1.28.1` installed.
  3. A missing pin fails the step instead of installing nothing -- settled by
     the step running under the runner's default `bash -e`: the assignment
     takes `grep`'s exit status, and `grep` exits 1 when no line matches.
- Reachability proof: the `pre-push-audit` job runs on every
  `pull_request_target` event and `pre-push-audit-main` on every push to
  `main`; both execute the edited `run` block.
- Affected surfaces: `.github/workflows/pre_push_audit.yml` (two steps),
  `tests/test_pre_push_audit_workflow.py`.
- Risk areas: the `pull_request_target` job reads `requirements.txt` from the
  trusted base checkout (the workspace), never from the PR tree, so a PR
  cannot choose what this step installs; a future second `mcp==` line.
- Reviewer rules triggered: R2, R11, R14.

### Boundary-change enumeration

N/A - no boundary change.

### Deployed-config probing

N/A - no guard/config boundary change.

### Files touched

- `.github/workflows/pre_push_audit.yml`
- `plans/PR-Pre-Push-Audit-MCP-Client.md`
- `tests/test_pre_push_audit_workflow.py`

## Mechanism

Each `PR-review tooling unit tests` step now starts with
`mcp_pin="$(grep -E '^mcp==' requirements.txt)"` and appends `"$mcp_pin"` to
its `pip install` line. `requirements.txt` stays the single owner of the
version, so a Dependabot bump there moves this step with it. In the
`pull_request_target` job the workspace is the trusted base checkout, so the
pin comes from `main`, as the rest of that job's executed code does.

## Intentional

- Read the pin instead of writing `mcp==1.28.1` into the workflow: a second
  literal would drift the first time `requirements.txt` is bumped, and the
  eval tests would then run against a client the app no longer uses.
- `pip install -c requirements.txt mcp` was rejected: `requirements.txt` has
  entries with extras (`uvicorn[standard]`), which pip refuses in a
  constraints file.
- Installing all of `requirements.txt` was rejected: it pulls the ASR and
  torch stack into a job that needs one package.
- The test is not skipped when `mcp` is absent: it is the only check that runs
  the real client.

## Deferred

- None.

Parked hardening: none.

## Verification

- Clean Python 3.11 venv, `pre-push-audit-main` step `run` block under
  `bash -e`: 1100 passed; `pip list` shows `mcp 1.28.1`.
- Same venv before the fix, step packages only, eval file: 1 failed
  (`ModuleNotFoundError: No module named 'mcp'`), 102 passed.
- New test against the `origin/main` workflow: 1 failed. Against a copy with
  `"$mcp_pin"` removed from the second job only: 1 failed. Restored:
  `tests/test_pre_push_audit_workflow.py` 19 passed.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/pre_push_audit.yml` | 10 |
| `plans/PR-Pre-Push-Audit-MCP-Client.md` | 126 |
| `tests/test_pre_push_audit_workflow.py` | 25 |
| **Total** | **161** |
