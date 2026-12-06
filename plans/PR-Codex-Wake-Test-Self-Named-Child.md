# PR-Codex-Wake-Test-Self-Named-Child

## Why this slice exists

Operator request (2026-12-05, "Yes, fix it here"), issue 2558: the required
`unit-gate` check fails on
`tests/test_codex_wake_run.py::test_scan_finds_a_child_whose_name_contains_the_delimiter`
whenever unit-gate runs the full suite. It blocks PR 2557 (invoicing MCP
structured line items), whose selection escalates to the full suite.

Evidence (issue 2558 comment): the failure follows the GitHub runner image.

| unit-gate run | runner image | mode | this test |
|---|---|---|---|
| 43898324090 (2026-11-16) | ubuntu-24.04 | FULL | passed |
| 45212880128 (2026-11-23) | ubuntu-26.04 | FULL | failed |
| 47555627218 attempts 1 and 2 (2026-12-05) | ubuntu-26.04 | FULL | failed |

`unit_gate.yml` runs on `ubuntu-latest`, which moved from 24.04 to 26.04
between those runs. Locally, on Ubuntu 24.04, the test passes.

### Problem-derived contract

- Root cause: the test needs a live process whose comm (the parenthesized
  second field of `/proc/<pid>/stat`) contains `") "`. It gets one by
  copying the runner's `sleep` executable to a file named `worker) hidden`
  and running the copy (`tests/test_codex_wake_run.py:1062-1069`). That only
  works if `sleep` is a standalone program that sleeps whatever its file
  name is. The test does not control that; the host's coreutils packaging
  does. If the copy exits at once, it is a zombie when the scan runs.
  `/proc/<pid>/comm` still reads `worker) hidden`, so the skip guard does not
  fire. But `_pgid_of` deliberately returns None for a zombie
  (`scripts/codex_wake_run.py:150-166`), so the scan drops it and the
  assertion fails. That 26.04's `sleep` is a multi-call binary that
  dispatches on its own name is the likely trigger. It is not verified on a
  26.04 host. The fix does not depend on it.
- The code under test is not implicated. `_pgid_of` splits at the LAST `")"`
  (`scripts/codex_wake_run.py:160`), and the same test passes on 24.04.
- Correct fix must touch/change: only the way the test produces its named
  process. The child must (a) be a real separate process in the test's
  process group, (b) carry a comm that contains `") "`, set by the kernel,
  and (c) be alive when the scan runs. A readiness handshake must
  establish (c), not a fixed sleep.
- Must not change: `scripts/codex_wake_run.py` and its zombie rule; any
  other test; `tests/unit_gate_baseline.txt` (the gate forbids baselining a
  regression); `.github/workflows/unit_gate.yml` and its runner image.

## Scope (this PR)

Ownership lane: dev-workflow/codex-wake-resume
Slice phase: Robust testing

1. `test_scan_finds_a_child_whose_name_contains_the_delimiter` starts a
   Python child that writes `work) two more` to `/proc/self/comm`, reports
   ready on stdout, and blocks in `signal.pause()` until the test kills it.
   The copied `sleep` binary and both of its skip paths are removed.
2. The test asserts its own premise before scanning: the child's
   `/proc/<pid>/comm` is exactly `work) two more`, and its stat line
   contains `(work) two more) `. A host where that does not hold fails
   loudly instead of skipping.
3. The name has two words after the delimiter. With the old one-word name
   (`worker) hidden`), a first-`")"` parse reads the parent pid where the
   group id belongs. The parent is the test runner, so that misparse still
   finds the child whenever the runner leads its own process group, and the
   test cannot catch the bug it exists for. Found while verifying this
   slice: under that misparse the old name passes when pytest is a group
   leader (it is in a Claude Code Bash command, and under `setsid`). With
   two words, the misparse reads the state letter there, which is never a
   group id, so the misparse fails the test in every process-group layout.

### Review Contract

- Acceptance criteria:
  1. The test no longer depends on any host executable other than the
     running Python interpreter (`sys.executable`). Settled by the diff of
     `tests/test_codex_wake_run.py`: no `shutil.which`, no `shutil.copy`.
  2. The child is alive and named before the scan. Settled by the test's
     own assertions: `ready` received on stdout, `/proc/<pid>/comm` equals
     `work) two more`, and the stat line contains `(work) two more) `.
  3. The test catches the parser bug it was written for whether or not the
     test runner leads its process group. Settled by a local mutation:
     `_pgid_of` replaced with a first-`")"` parse through a pytest plugin
     makes this test fail with pytest as a group leader and with pytest as
     a non-leader child, and the unmodified parser passes in both layouts
     (Verification). The old name's mutant result in the leader layout is
     recorded there too.
  4. The test passes on the current CI runner image (ubuntu-26.04). Settled
     by this PR's own `unit-gate` run (selected file) and
     `codex_wake_bridge_checks` run (path trigger on this test file).
  5. Nothing else in the file changes, and the rest of
     `tests/test_codex_wake_run.py` passes locally (Verification).
- Reachability proof: N/A for a product surface (test-only change). The
  test drives the real `runner.process_group_members` against a real
  process, as before.
- Affected surfaces: `tests/test_codex_wake_run.py` (one test function).
  CI jobs that run it: `unit-gate` and `codex_wake_bridge_checks`.
- Risk areas: a test that silently stops testing its premise (covered by
  criteria 2 and 3); a child left running after a failure (the `finally`
  kills and reaps it); a hang if the child never reports ready (it exits
  on any error before printing, so the read sees end of file).
- Reviewer rules triggered: R1, R2, R12, R13, R14. R12 because the slice
  exists to make a required CI gate pass. R13 because the fix removes the
  dependency on host binary packaging instead of special-casing 26.04.

### Boundary-change enumeration

N/A - no boundary change. The test changes. The parser and scan it
exercises do not.

### Deployed-config probing

N/A - no guard/config boundary change.

### Files touched

- `plans/PR-Codex-Wake-Test-Self-Named-Child.md`
- `tests/test_codex_wake_run.py`

## Mechanism

The child is `sys.executable -c <code> "work) two more"`, started with
`stdout=PIPE` and no new session, so it stays in the test's process group.
It writes its argument to `/proc/self/comm`. The kernel then reports that
name as the comm of the process, which is what `/proc/<pid>/stat` puts in
parentheses. The child prints `ready`, flushes, and calls `signal.pause()`.
The test reads one line from the child's stdout. Receiving `ready` proves
the rename happened and the child is running. The test then checks the
premise (comm and stat line) and scans the group. `finally` kills the child,
waits for it, and closes the pipe, whatever the outcome.

Python is the one host program the test is guaranteed to have, because it
is running the test. Writing `/proc/self/comm` is the kernel's documented
way for a process to set its own name, so the name no longer depends on
how coreutils is packaged.

## Intentional

- Assert the premise rather than skip. The old skips ("no sleep binary",
  "kernel did not keep the delimiter") were escape hatches for the copied
  binary. The test now sets the name itself, so if the name is not what it
  set, the test is broken and must say so.
- Rejected: pinning `unit_gate.yml` to `ubuntu-24.04`. That hides the test's
  dependency on the runner image until 24.04 is retired, and it changes a
  required gate's environment for every PR.
- Rejected: adding the test to `tests/unit_gate_baseline.txt`. The gate
  forbids it ("Fix the test (do not baseline it)"), and it would drop
  coverage of a real parser bug.
- Rejected: copying a different binary. Every coreutils program has the
  same packaging dependency.

## Deferred

- None. Confirming the exact 26.04 coreutils mechanism does not change this
  fix, so it is not pursued.

Parked hardening: none.

## Verification

Run locally on 2026-12-05 (Ubuntu 24.04, Python from the repo venv).

- `pytest tests/test_codex_wake_run.py -q` -> 232 passed, 8 skipped. The
  skips are the unrelated stored-session test at line 2795.
- Criterion 3, mutation through a pytest plugin that replaces `_pgid_of`
  with a first-`")"` parse, run with `-k delimiter`:
  - real parser, pytest leading its process group -> 1 passed;
  - real parser, pytest as a non-leader child of a wrapper -> 1 passed;
  - mutant, pytest leading its group -> 1 failed;
  - mutant, non-leader child -> 1 failed;
  - mutant, under `setsid` -> 1 failed.
  The same mutant against the first version of this change (the old
  one-word name `worker) hidden`), with pytest leading its group (the
  default in a Claude Code Bash command, and under `setsid`) -> 1 passed,
  so the old name could not catch the bug there (Scope item 3). The same
  mutant also fails the three delimiter rows of the existing `_pgid_of`
  unit tests, which confirms it is applied.
- `python scripts/check_guard_class_closure.py --base origin/main --strict`
  on the committed branch -> "OK: no guard-shaped change without a
  property test."
- `bash scripts/check_ascii_python.sh` -> exit 0.
- Pending on CI: this PR's `unit-gate` and `codex_wake_bridge_checks` on
  ubuntu-26.04 (criterion 4).

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Codex-Wake-Test-Self-Named-Child.md` | 190 |
| `tests/test_codex_wake_run.py` | 61 |
| **Total** | **251** |
