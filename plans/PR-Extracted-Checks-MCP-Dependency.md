# PR-Extracted-Checks-MCP-Dependency

## Why this slice exists

The `extracted-checks` CI job stops at collection on `main` and has done so
since #2596. It was seen on #2607, the first PR since then to start the job.
The job is not a required check, so nothing blocked on it and nobody saw it.

### Problem-derived contract

- Root cause: two things together.
  1. #2596 made `tests/test_mcp_content_ops_marketer_verify.py` import the
     real MCP SDK. The job runs that file, and its install step does not
     install `mcp`.
  2. The job runs 27 test files that its path filters do not name, that
     file among them. Editing one of them does not start the job, so the
     break landed unseen. The enrollment audit checks the filters only for
     tests whose names match its patterns.
- Correct fix must touch/change: the job's install step (install `mcp`),
  the job's two path filters (name every test the runner runs), and the
  audit (require that for every runner test, whatever its name).
- Must not change: which tests the runner runs; the job's other packages;
  the audit's existing rules.

## Scope (this PR)

Ownership lane: dev-workflow/extracted-pipeline-ci
Slice phase: Workflow/process
Max files: 4

1. `.github/workflows/extracted_pipeline_checks.yml` -- install `mcp` at the
   version `requirements.txt` pins; add `requirements.txt` and the 27
   uncovered runner tests to the `pull_request` and `push` path filters.
2. `scripts/audit_extracted_pipeline_ci_enrollment.py` -- the two filter
   checks cover every test the runner runs as well as the pattern matches.
3. `tests/test_audit_extracted_pipeline_ci_enrollment.py` -- four tests.
4. This plan.

### Review Contract

- Acceptance criteria:
  - A1. In a clean Python 3.10 environment holding the job's packages plus
    `mcp`, the runner's pytest block collects and passes. Without `mcp` it
    stops on `tests/test_mcp_content_ops_marketer_verify.py`.
  - A2. A runner test that neither filter names fails the audit for both
    filters: `test_audit_reports_runner_test_outside_both_filters`.
  - A3. A runner test named in one filter only fails for the other:
    `test_audit_reports_runner_test_outside_one_filter`.
  - A4. A runner test named in both passes:
    `test_audit_accepts_runner_test_named_in_both_filters`.
  - A5. The audit passes on this repository:
    `test_audit_of_this_repository_passes`.
  - A6. The install step fails when `requirements.txt` has no `mcp` pin.
- Reachability proof: the workflow file is in its own path filters, so this
  PR starts the job; the pre-push hook runs the audit.
- Affected surfaces: one CI job and one audit script. No application code.
- Risk areas: the job starts on more PRs than before (those that edit one
  of the 27 files or `requirements.txt`). It is not a required check.
- Not covered: edits to application modules the runner's tests import do
  not start the job unless a filter already names them. That is how the
  `numpy` break from #2603 went unseen until #2607. See Deferred.
- Reviewer rules triggered: R2, R10, R12, R14.

### Closure declarations

- **Tests whose edit must start the job: OPEN, DERIVED.** The set is read
  from the runner script on every audit run; no list is kept by hand.
- **Packages the job needs: OPEN.** Found by running the job; this PR adds
  the one that is missing today.

### Boundary-change enumeration

The audit's filter rule widens from "tests matching the name patterns" to
"those plus every test path in the runner script". Both sides are tested:
A2 and A3 (must fail), A4 and A5 (must pass). A runner test covered by a
glob filter counts as covered, as before.

### Deployed-config probing

Not applicable: nothing here runs in the deployed process.

### Files touched

- `.github/workflows/extracted_pipeline_checks.yml`
- `plans/PR-Extracted-Checks-MCP-Dependency.md`
- `scripts/audit_extracted_pipeline_ci_enrollment.py`
- `tests/test_audit_extracted_pipeline_ci_enrollment.py`

## Mechanism

The install step reads the line `mcp==...` from `requirements.txt` into a
variable and installs it. The step runs under `bash -e`, so a missing pin
fails the assignment and the step. The audit builds one set, the pattern
matches plus the runner's test paths, and checks both filters against it.

mechanism: the version comes from the one pin the application uses; the
filter rule reads the runner script | strongest available at this owner:
the same (a third copy of the version, or a hand-kept list of files, would
drift) | justified.

restriction: every runner test must be named by both filters | an edit to a
test the job runs must start the job | kept.

## Intentional

- **`mcp` is installed, not the whole of `requirements.txt`.** The job is a
  deliberately small environment; that is what caught the `numpy` import in
  #2607.
- **The file stays in this job's runner.** The enrollment audit requires
  Content Ops tests there, and the test passes once the package is present.
- **`requirements.txt` joins the filters,** because the job now reads it.

## Deferred

- Starting the job when an application module its tests import is edited.
  Naming every such module by hand would not hold; it needs a derived rule
  or a broader trigger, which changes how often the job runs.
- Whether `extracted-checks` should be a required check.

Parked hardening: none.

## Verification

- A1: clean Python 3.10 environment, the job's install line plus
  `mcp==1.28.1`, the runner's pytest block: passes. The same without `mcp`:
  one collection error, on the file named above.
- The audit tests and the three test files that read this workflow pass.
- Mutations, each restored: the audit rule put back to pattern matches only
  (A2 and A3 fail); one runner test removed from the push filter (the audit
  reports it).
- A6: the step's two lines under `bash -e` with a pin (installs it) and
  with an empty `requirements.txt` (exits non-zero before installing).

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/extracted_pipeline_checks.yml` | 61 |
| `plans/PR-Extracted-Checks-MCP-Dependency.md` | 142 |
| `scripts/audit_extracted_pipeline_ci_enrollment.py` | 7 |
| `tests/test_audit_extracted_pipeline_ci_enrollment.py` | 59 |
| **Total** | **269** |
