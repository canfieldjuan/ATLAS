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
  `tests/test_memory_quality.py` so its repetition tests pass in the unit run
  and can also run on the real model; the unit-gate baseline to drop the entry
  that now passes; the manual script moves out of `tests/`.
- Must not change: any file under `atlas_brain`; the list of faked names; what
  an ordinary run fakes.

## Scope (this PR)

Ownership lane: testing/unit-gate
Slice phase: Workflow/process
Max files: 9

1. A `real_packages` marker and an `ATLAS_TEST_REAL_PACKAGES=1` switch in
   conftest.
2. `TestRepetitionDetection` runs in the unit suite on a stand-in for the
   third-party model package; `TestRepetitionDetectionRealModel` runs the
   same tests on the real model and carries the marker.
3. `tests/test_voice_omni.py` moves to `scripts/voice_omni_smoke.py`,
   unchanged.
4. `tests/maturity_sweep/baseline_scripts.json` records the moved script.
5. One unit-gate baseline entry removed.

### Review Contract

- Acceptance criteria:
  1. In an ordinary run the four `TestRepetitionDetection` tests pass, and
     the one that was a known failure fails again if the detector's threshold
     comparison is broken -- settled by the run output and a mutation.
  2. In an ordinary run, and with the switch set to any value other than `1`,
     the four `TestRepetitionDetectionRealModel` tests are skipped with a
     reason that names the switch; with `ATLAS_TEST_REAL_PACKAGES=1` nothing
     is faked and they pass against the real model -- settled by local runs.
  3. A `real_packages` test can never run against the fakes -- settled by a
     new marked test that asserts the switch is on and no listed name is a
     mock; if the skip stopped applying it would run and fail.
  4. `tests/unit_gate_baseline.txt` shrinks by one entry and grows by none.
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
- `tests/unit_gate_baseline.txt`

## Mechanism

`tests/conftest.py` reads `ATLAS_TEST_REAL_PACKAGES` once, next to the list of
faked names. Off (the default): every listed name is a `MagicMock`, as before,
and `pytest_collection_modifyitems` adds a skip to each item marked
`real_packages`. On: no name is faked and marked items run.

`TestRepetitionDetection` drops its import probe. A fixture puts a small
stand-in `sentence_transformers` package in `sys.modules` for the duration of
each test (`patch.dict`, the scoped form conftest allows). Its model turns
text into a normalised word-count vector: the same text gives the same vector,
different words give a low score. The real embedding service loads that model
and the real detector uses the service, so the cache, the threshold and the
session isolation are exercised for real. The fixture puts the service's
loaded model back as it found it.

`TestRepetitionDetectionRealModel` subclasses it, carries the marker, and
replaces only the package fixture: it uses the installed package
(`pytest.importorskip`) and so the real model.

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
- **The repetition tests are not simply skipped in the unit run.** The unit
  gate does not let a known failure become a skip: removing the entry needs a
  real pass, and keeping it is reported as stale. Two pushes that tried each
  were rejected. The stand-in is for the third-party model package only; no
  Atlas function or class is patched.
- **The fixture sets two private attributes of the embedding service.** The
  service is a process-wide singleton with no reset; saving and restoring
  `_model` and `_dimension` keeps another test's loaded model intact.
- **One new entry in the scripts maturity baseline.** Every file under
  `scripts/` counts as sensitive, so the moved script is reported as having no
  test file. That was already true in `tests/`, where the sweep does not look.
  It records from a microphone and needs a running server, so a test of it
  would be a test of fakes. Only this entry is added; nothing else in the
  baseline changes.
- **No CI job runs the real-model tests.** That needs model weights on the
  runner; see Deferred.

## Deferred

- A scheduled CI job that runs `-m real_packages` with cached model weights.
  Follow-up when a runner with the weights is available.

Parked hardening: none.

## Verification

Local, `tests/test_memory_quality.py` and `tests/test_no_dead_module_stubs.py`:

- Ordinary run: 64 passed, 5 skipped; the skip reason names the switch.
- The former baseline node alone
  (`TestRepetitionDetection::test_exact_repeat_detected`): 1 passed.
- Mutation, the detector's threshold comparison made never true: that node
  fails (1 failed, 57 passed, 4 skipped in the memory-quality file). Restored.
- `ATLAS_TEST_REAL_PACKAGES=1`, CPU only, model from the local cache, both
  files: 69 passed, none skipped.
- Maturity sweeps for `atlas_brain/memory`, `atlas_brain/services/embedding`
  and `scripts` with the CI arguments: ratchet gate passed.
- ASCII check: passed. Lint: no finding that is not already on main.

## Estimated diff size

| File | LOC |
|---|---:|
| `docs/progress/conversation_mode_implementation.md` | 2 |
| `plans/PR-Test-Real-Package-Markers.md` | 178 |
| `pytest.ini` | 1 |
| `scripts/voice_omni_smoke.py` | 0 |
| `tests/conftest.py` | 18 |
| `tests/maturity_sweep/baseline_scripts.json` | 6 |
| `tests/test_memory_quality.py` | 74 |
| `tests/test_no_dead_module_stubs.py` | 15 |
| `tests/unit_gate_baseline.txt` | 1 |
| **Total** | **295** |
