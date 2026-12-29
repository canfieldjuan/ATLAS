# PR-Test-Real-Package-Markers

## Why this slice exists

Deferred from #2595 and carried through #2596, #2597 and #2599. Two files in
`tests/` need a package for real that `tests/conftest.py` replaces with a
`MagicMock` for the whole run:

1. `tests/test_memory_quality.py::TestRepetitionDetection` loads the real
   sentence-transformers model. Its guard was
   `try: from sentence_transformers import SentenceTransformer`, which always
   succeeds against the fake, so the class was never skipped: it ran against a
   `MagicMock`, one test failed (it is in `tests/unit_gate_baseline.txt`) and
   the others passed without proving anything. Nothing could make it run for
   real either, because conftest faked the package unconditionally.
2. `tests/test_voice_omni.py` is not a test. It has no test function; it is a
   manual script that records from the microphone and talks to a running
   server. Pytest imported it on every collection and collected nothing.

### Problem-derived contract

- Root cause: conftest decides real or fake once for the run, and there was no
  way for a test to say it needs the real package, nor for a run to ask for
  real packages.
- Correct fix must touch/change: `tests/conftest.py` (the decision point) to
  offer one explicit switch; `pytest.ini` to register the marker;
  `tests/test_memory_quality.py` to use it; the manual script moves out of
  `tests/`.
- Must not change: any file under `atlas_brain`; the list of faked names; what
  an ordinary run fakes.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 9

1. A `real_packages` marker and an `ATLAS_TEST_REAL_PACKAGES=1` switch in
   conftest.
2. `TestRepetitionDetection` carries the marker.
3. `tests/test_voice_omni.py` moves to `scripts/voice_omni_smoke.py`,
   unchanged.
4. `tests/maturity_sweep/baseline_scripts.json` records the moved script.

### Review Contract

- Acceptance criteria:
  1. In an ordinary run, and with the switch set to any value other than `1`,
     the four `TestRepetitionDetection` tests are skipped with a reason that
     names the switch, and every listed package is still a fake -- settled by
     the run output and by the existing guard test.
  2. With `ATLAS_TEST_REAL_PACKAGES=1` nothing is faked and the four tests
     pass against the real model -- settled by a local run on CPU.
  3. A `real_packages` test can never run against the fakes -- settled by a
     new marked test that asserts the switch is on and no listed name is a
     mock; if the skip stopped applying it would run and fail.
  4. `tests/unit_gate_baseline.txt` is unchanged.
- Reachability proof: the marker is applied in `pytest_collection_modifyitems`,
  which runs for every selection; the switch is read where the fakes are
  installed.
- Affected surfaces: test collection only.
- Risk areas: with the switch on, tests written against the fakes may fail;
  the switch is meant to be used with `-m real_packages`.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

The skip rule: marked and switch off -> skipped; marked and switch `1` -> runs;
unmarked -> unchanged. Switch values `0`, empty and unset all mean off; only
the exact string `1` means on.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `docs/progress/conversation_mode_implementation.md`
- `plans/PR-Test-Real-Package-Markers.md`
- `pytest.ini`
- `scripts/voice_omni_smoke.py`
- `tests/conftest.py`
- `tests/maturity_sweep/baseline_scripts.json`
- `tests/test_memory_quality.py`
- `tests/test_no_dead_module_stubs.py`

## Mechanism

`tests/conftest.py` reads `ATLAS_TEST_REAL_PACKAGES` once, next to the list of
faked names. Off (the default): every listed name is a `MagicMock`, as before,
and `pytest_collection_modifyitems` adds a skip to each item marked
`real_packages`. On: no name is faked and marked items run.

`TestRepetitionDetection` replaces its import probe with the marker, and calls
`pytest.importorskip("sentence_transformers")` in setup so a machine without
the package skips instead of erroring when the switch is on.

`tests/test_no_dead_module_stubs.py` already asserts that every listed name is
a mock; it now expects the opposite when the switch is on, and gains the marked
test described in criterion 3.

## Intentional

- **One switch for all listed packages, not one per package.** The model
  packages import each other (sentence-transformers needs torch and
  transformers); a per-package switch would allow mixes that cannot work, and
  the point of the conftest list is that a run has one answer.
- **Only the exact value `1` turns it on.** A stray `0` or `false` must not
  load models.
- **The manual voice script is moved, not marked.** A file with no test
  function cannot carry a marker; it belongs with the other operator scripts.
  Its content is unchanged, including lint findings it already had.
- **The unit-gate baseline entry for `test_exact_repeat_detected` stays.**
  The gate accepts a removal only when the node passes for real in the unit
  run; this one is now skipped there, so the first push, which removed it, was
  rejected. It leaves the baseline when a job runs it against the real model.
- **One new entry in the scripts maturity baseline.** Every file under
  `scripts/` counts as sensitive, so the moved script is reported as having no
  test file. That was already true in `tests/`, where the sweep does not look.
  It records from a microphone and needs a running server, so a test of it
  would be a test of fakes. Only this entry is added; nothing else in the
  baseline changes.
- **No CI job runs the real-model tests.** That needs model weights on the
  runner; see Deferred.

## Deferred

- A scheduled CI job that runs `-m real_packages` with cached model weights,
  and with it the removal of the unit-gate baseline entry. Follow-up when a
  runner with the weights is available.

Parked hardening: none.

## Verification

Local, `tests/test_memory_quality.py` and `tests/test_no_dead_module_stubs.py`:

- Ordinary run: 60 passed, 5 skipped; the skip reason names the switch. Same
  with the unit selection (`-m "not integration and not e2e"`) and with the
  switch set to `0`.
- `ATLAS_TEST_REAL_PACKAGES=1 -m real_packages`, CPU only, model from the
  local cache: 5 passed, 60 deselected.
- `ATLAS_TEST_REAL_PACKAGES=1`, the whole guard file: 7 passed.
- Scripts maturity sweep with the CI arguments: ratchet gate passed.
- ASCII check: passed. Lint: no finding that is not already on main.

## Estimated diff size

| File | LOC |
|---|---:|
| `docs/progress/conversation_mode_implementation.md` | 2 |
| `plans/PR-Test-Real-Package-Markers.md` | 159 |
| `pytest.ini` | 1 |
| `scripts/voice_omni_smoke.py` | 0 |
| `tests/conftest.py` | 18 |
| `tests/maturity_sweep/baseline_scripts.json` | 6 |
| `tests/test_memory_quality.py` | 11 |
| `tests/test_no_dead_module_stubs.py` | 15 |
| **Total** | **212** |
