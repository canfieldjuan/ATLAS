# PR-CI-Real-Package-Tests

## Why this slice exists

Deferred from #2600. That PR added the `real_packages` marker and the
`ATLAS_TEST_REAL_PACKAGES=1` switch, and marked five tests that need the real
model packages. No CI job sets the switch, so those tests run nowhere but on a
developer's machine: a change that breaks repetition detection on the real
sentence-transformers model, or a package upgrade that does, would merge
unseen.

### Problem-derived contract

- Root cause: the marked tests have no runner.
- Correct fix must touch/change: one new workflow that installs the real
  packages, sets the switch and runs every marked test.
- Must not change: any test, `tests/conftest.py`, any file under
  `atlas_brain`, the unit gate.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 2

1. `.github/workflows/atlas_real_package_tests.yml` (new).

### Review Contract

- Acceptance criteria:
  1. The job runs every test marked `real_packages` with nothing faked, and
     they pass -- settled by the job's own run on this PR.
  2. The job fails if a marked test is skipped -- settled by running its test
     step locally with the switch off: the step exits non-zero.
  3. The job fails if no test file carries the marker -- settled by reading
     the step.
- Reachability proof: the workflow triggers on its own file, so it runs on
  this PR; afterwards on the files the marked tests exercise, weekly, and on
  demand.
- Affected surfaces: CI only.
- Risk areas: the model is downloaded from the model hub on each run; a hub
  outage fails the job. It is not a required check.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

N/A - no guard, validator or admission rule in product code changes.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `.github/workflows/atlas_real_package_tests.yml`
- `plans/PR-CI-Real-Package-Tests.md`

## Mechanism

The job installs `requirements.txt`, which already pins torch, transformers
and sentence-transformers, sets `ATLAS_TEST_REAL_PACKAGES=1` and hides any GPU.
Its test step lists the test files that contain `pytest.mark.real_packages`,
fails if there are none, runs them with `-m real_packages`, and fails if the
output reports a skip.

It runs on pull requests and pushes to main that touch the workflow, the
requirements, `pytest.ini`, the detector, the embedding service, conftest or
the two marked test files; every Monday; and on manual dispatch.

## Intentional

- **Marked files are found from the tree, not listed in the job.** A new
  marked test file is picked up without editing the workflow.
- **A weekly run.** The model and its packages change outside this
  repository, so a break can arrive without a diff here.
- **No model cache.** The model is small; a cache would need a new
  third-party action in the repository for little gain.
- **Not added to the required checks.** It depends on an outside download.
  Making it required is the operator's call.

## Deferred

- Pinning the model revision the embedding service loads. Follow-up: a
  product change with its own contract.

Parked hardening: none.

## Verification

- The job's test step run locally with the switch on (CPU, cached model): the
  two marked files are found; 5 passed, 64 deselected.
- The same step with the switch off: 5 skipped, the skip check fires and the
  step exits 1.
- The workflow file parses as YAML with the four triggers.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_real_package_tests.yml` | 77 |
| `plans/PR-CI-Real-Package-Tests.md` | 102 |
| **Total** | **179** |
