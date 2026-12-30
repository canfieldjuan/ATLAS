# PR-Embedding-Shared-Service

## Why this slice exists

Implements the accepted contract
`plans/PR-Embedding-Shared-Service-Contract.md` (S1 to S6, criteria C1 to
C9). Repetition detection used the shared embedding service only when it was
already loaded, and nothing loaded it; the intent router built and loaded a
private one. So the running service never flagged a repeat, and the tests
passed only because a fixture loaded the service by hand.

Diff-budget override: the product change is about 100 added lines across three files; the new test file that proves the contract's criteria is the largest part and the plan doc is the rest. The provider, its two holders and their tests are one behavior and cannot be reviewed apart.

### Problem-derived contract

- Root cause: two holders of the same model each decided for themselves
  where it comes from and who loads it. The detector assumed someone else
  loads the shared service; the router never used it.
- Correct fix must touch/change: the embedding service module (one provider
  keyed by identity; a lock around `load()`), the router (take its service
  from the provider; stop unloading a shared service), the detector (ask the
  provider for its identity; start the load itself, off the calling thread).
- Must not change: the pin rule in the service constructor, route
  definitions and thresholds, the repetition threshold, correction
  detection, the FAQ clustering port, `scripts/rag_learning.py`.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 7

1. `atlas_brain/services/embedding/sentence_transformer.py` --
   `get_embedding_service(model_name, *, device, revision)` returns one
   service per identity; `load()` holds a per-service lock and publishes the
   model last; `reset_embedding_services()` for test isolation.
2. `atlas_brain/services/intent_router.py` -- both loads take the service
   from the provider; `unload()` drops the router's reference only.
3. `atlas_brain/memory/quality.py` -- `_get_embedder` asks the provider for
   the detector identity, starts one background load when needed, waits 5
   minutes after a failure, and logs S6's two lines.
4. `tests/test_embedding_shared_service.py` (new) -- C1 to C6, F2.
5. `tests/test_memory_quality.py` -- the hand-load fixture is removed (C9);
   the detector's own first turn loads the model; the real-model class goes
   through `get_quality_detector()` and gains the reworded-repeat test (C7).
6. `tests/conftest.py` -- every test starts and ends with no shared service.

### Execution model (R8, AGENTS.md 3k.4)

As the contract states it; this PR adds nothing to it. In-process threads
only, nothing durable. Components, all standard library, none hand-rolled:

- `_services_lock` (a `threading.Lock`) around the provider's dictionary:
  lookup-or-create is one step, which closes S1 for any number of callers.
- `SentenceTransformerEmbedding._load_lock` (a `threading.Lock`) held for the
  whole of `load()`, with the already-loaded check inside it: at most one
  construction of the model per service for every interleaving of callers.
- `self._model = model` is the last statement of a successful load, after
  the dimension is read, so `is_loaded` is never true for a partial model.

The detector's `_loading` and `_load_failed_at` are not locks and no
invariant rests on them. The load thread marks the model loaded, then
writes the failure time (on failure), then clears `_loading`; a reader on
the event-loop thread between those writes skips at most one turn.

Assumptions not covered by the components: `detect()` is called from one
thread; the session cache is touched only there; a load cannot be
cancelled (daemon thread); the wait uses a monotonic clock; the router
blocks while it waits for a load another holder started.

### Review Contract

- Acceptance criteria (ids are the contract's):
  - C1. `test_the_same_identity_is_the_same_service`,
    `test_a_different_identity_is_a_different_service` (model, revision,
    device).
  - C2. `test_default_settings_hold_one_copy_of_the_model`,
    `test_a_router_on_another_model_leaves_the_detector_on_the_default`.
  - C3. `test_repeats_are_detected_with_no_router` (also S6's info line,
    once).
  - C4. `test_the_first_turn_returns_while_the_model_loads`,
    `test_the_router_and_the_detector_share_one_load`.
  - C5. `test_a_failed_load_warns_once_and_retries_after_the_wait`,
    `test_a_persistent_failure_costs_one_attempt_per_wait`.
  - C6. `test_the_device_is_never_left_to_the_package`,
    `test_the_default_device_is_the_cpu`, and the device asserted in both C2
    tests.
  - C7. `TestRepetitionDetectionRealModel` (marked `real_packages`), through
    `get_quality_detector()`, including `test_reworded_repeat_detected`.
  - C8. `TestCorrectionDetection` and the other classes in
    `tests/test_memory_quality.py` pass unchanged.
  - C9. The `_loaded_embedding_service` fixture is gone.
  - F2. `test_a_turn_that_fails_to_embed_is_skipped_and_the_next_is_normal`.
  - Concurrency. `test_unloading_the_router_keeps_the_shared_service`.
- Reachability proof: the tests drive `SemanticIntentRouter.load_sync()` and
  `MemoryQualityDetector.detect()` with only the third-party package
  replaced; C7 runs in the `atlas-real-package-tests` job on this PR.
- Affected surfaces: `memory_quality` metadata on stored user turns
  (repetition fields begin to appear); nightly memory sync, which copies it;
  two log lines; `get_embedding_service`'s signature (its only callers are
  the two holders).
- Risk areas: recorded data changes from "never flags a repeat" to "flags
  repeats". Nothing acts on the flag beyond storing and logging it.
- Reviewer rules triggered: R2, R8.

### Closure declarations

- **Holders of the provider: CLOSED, ENUMERATED.** The intent router and the
  repetition detector. A search of `atlas_brain`, `scripts`, `tests` and the
  extracted packages finds no other caller of `get_embedding_service`.
- **Other constructions of the service class: OPEN, DERIVED.** They keep
  building their own object and stay under the constructor's pin rule.
- **Detector load states: CLOSED, ENUMERATED.** Not requested, loading,
  loaded, failed (waiting), failed (retry due). Each is reached in C3 to C5.

### Boundary-change enumeration

One new admission rule: `get_embedding_service` refuses a device that is not
a non-empty string. Probed on both sides: `"cpu"` and `"cuda"` are accepted
(C1), `None` and `""` raise (C6). The device is not checked against a list
of device names; the third-party package owns that.

### Deployed-config probing

Read on 2026-12-29, names only: neither environment file of the `atlas-api`
user unit, nor the unit's own environment, sets any
`ATLAS_INTENT_ROUTER_*` name. So the service runs the default model, pin and
`cpu` device, the router and the detector share one identity, and deploy
holds one copy of the model. This reaches the service at the next runtime
cutover.

### Files touched

- `atlas_brain/memory/quality.py`
- `atlas_brain/services/embedding/sentence_transformer.py`
- `atlas_brain/services/intent_router.py`
- `plans/PR-Embedding-Shared-Service.md`
- `tests/conftest.py`
- `tests/test_embedding_shared_service.py`
- `tests/test_memory_quality.py`

## Mechanism

`sentence_transformer.py`: the module-level single service becomes a
dictionary keyed by `(model name, revision, device)`. The key is read from a
constructed candidate, so the constructor's pin rule decides the revision
and "default model, no revision" and "default model at the pin" are one
identity. `load()` takes the service's lock, and assigns `self._model` last.

`intent_router.py`: `_new_embedder` becomes `_shared_embedder`, which asks
the provider with the router's three settings and keeps the unpinned-model
warning. `unload()` no longer unloads the service.

`quality.py`: `_get_embedder` asks the provider for the default model on the
router's device setting. Loaded: return it (first time, log the info line).
Not loaded: return `None`, after starting a daemon thread that calls
`load()`, unless one is running or one failed less than
`LOAD_RETRY_SECONDS` ago. The clock is injectable for tests.

mechanism: one keyed provider plus standard-library locks | strongest
available at this owner: the same | justified.

restriction: device must be named | the package picks the GPU when given
`None`, and GPU use on this machine is the operator's decision | kept.
restriction: 5-minute wait after a failed load | bounds repeated
multi-second failures and warnings; no cap on attempts | kept.

## Intentional

- **`tests/conftest.py` gains an isolation fixture,** which the contract's
  file list did not name. The services are now process-wide by identity, so
  without it a stand-in model loaded by one test would be the loaded model
  of the next.
- **`get_embedding_service` defaults to `cpu`,** not to "let the package
  choose" (I5).
- **Tests replace only the third-party package** and assert what Atlas asked
  it to construct, on which thread, and what the detector then returned.
- **`unload()` on the service class is unchanged.** Only the router stops
  calling it.

## Deferred

- Routing the FAQ port's model through the provider.
- Making the repetition threshold or model a setting.
- Acting on the repetition flag in replies or retrieval.
- `graphiti-wrapper` model revision.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- `tests/test_embedding_shared_service.py`,
  `tests/test_embedding_model_revision.py` and `tests/test_memory_quality.py`
  in the ordinary run, with the database port pointed away from the live
  database.
- The `real_packages` tests of the same files on the real model, CPU only,
  from the local cache.
- Six mutations, each restored afterwards and each failing at least one new
  test: no load lock; provider returns a new service each time; device left
  out of the identity; no wait after a failed load; load on the calling
  thread; router `unload()` unloads the shared service.
- `tests/test_intent_router.py` fails the same 12 tests with and without the
  change in the ordinary run.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/memory/quality.py` | 72 |
| `atlas_brain/services/embedding/sentence_transformer.py` | 53 |
| `atlas_brain/services/intent_router.py` | 24 |
| `plans/PR-Embedding-Shared-Service.md` | 217 |
| `tests/conftest.py` | 17 |
| `tests/test_embedding_shared_service.py` | 331 |
| `tests/test_memory_quality.py` | 63 |
| **Total** | **777** |
