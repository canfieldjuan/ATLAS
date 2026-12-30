# PR-Embedding-Shared-Service-Contract

## Why this slice exists

Deferred from #2602 and #2603. Atlas stores two quality signals with every
conversation turn: correction (a text pattern) and repetition (the turn is
close in meaning to an earlier turn of the same session). Repetition needs an
embedding model. The detector asks for "the shared embedding service" and
uses it only when it is already loaded. Nothing loads it. The intent router,
which the detector's own comment says it shares a model with, builds and
loads a separate, private service. So in the running service repetition is
never detected, and the code reports nothing about it.

This document is the contract only. It changes no code. Implementation starts
after the operator accepts it.

### Problem-derived contract

What the code does today (read from the tree at `da2592437`):

- `atlas_brain/memory/quality.py:136-145` -- `_get_embedder` calls
  `get_embedding_service()` and returns it only when `is_loaded` is true.
  Otherwise, and on any exception, it returns `None` with no log line.
  Line 181-182: with `None`, repetition is skipped.
- `atlas_brain/services/embedding/sentence_transformer.py:150-158` --
  `get_embedding_service()` creates the shared service and does not load it.
  No other module calls `load()` on it: its only callers are `quality.py:139`
  and tests.
- `atlas_brain/services/intent_router.py:604-610` -- the router builds its own
  `SentenceTransformerEmbedding` from its settings. `:626` and `:669` assign
  it to `self._embedder`; `:723` loads the router on its first query.
- `atlas_brain/capabilities/device_resolver.py:139-146` -- the device resolver
  takes the router's embedder through `router.get_embedder()`. This is the
  sharing the detector's comment describes, and the detector does not do it.
- `atlas_brain/services/embedding/sentence_transformer.py:37,72` -- the shared
  service is built with `device=None`, which leaves the choice of CPU or GPU
  to the third-party package. The router passes its setting, default `cpu`
  (`atlas_brain/config.py:1810-1813`).
- `atlas_brain/agents/graphs/atlas.py:1433-1434` and
  `atlas_brain/voice/launcher.py:690-691` -- the two places a turn is checked.
  Both are coroutines on the event loop and call `detect()` directly, so
  anything `detect()` does inline blocks the loop.
- `tests/test_memory_quality.py:327-337` -- the repetition tests load the
  shared service by hand in a fixture before each test. That step has no
  counterpart in the application, which is why the tests pass while the
  feature is off.

Observed on this machine (`journalctl --user -u atlas-api.service`, last 14
days): 4 lines "Loading embedding model", 4 lines "Semantic intent router
loaded", 0 lines "Quality signal: repetition". Every model load is paired
with a router load, so the shared service was not loaded in that window. The
same window has 0 "Quality signal: correction" lines, so the log alone does
not show how many conversation turns were stored; the conclusion rests on the
code above.

Router load time in those lines: 6.87 s and 9.04 s, model plus route
centroids. A load on the event loop would stall every request for that long.

What a correct fix must do, derived from the problem alone:

1. Give repetition detection a loaded model without depending on the router
   being enabled or having served a query.
2. Not hold two copies of the same model in one process.
3. Not load a model on the event loop.
4. Not let a package default put the model on the GPU.
5. Say in the log when repetition detection is unavailable and why.
6. Test through the path the application uses, with no hand-loaded service.

A fix that only makes the detector call `load()` inline satisfies 1 and fails
2, 3 and 4. A fix that only points the detector at the router's embedder
satisfies 2 and fails 1.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 1

1. `plans/PR-Embedding-Shared-Service-Contract.md` (this file).

### Terms

- **Default model**, **pinned revision**: as defined by
  `plans/PR-Embedding-Model-Revision-Contract.md`.
- **Embedder identity**: the triple (model name, revision, device) after the
  constructor's revision rule has been applied.
- **Provider**: the one process-wide function that returns the service for an
  identity.
- **Detector**: `MemoryQualityDetector`.
- **Detector identity**: (default model, pinned revision, the device named by
  `ATLAS_INTENT_ROUTER_EMBEDDING_DEVICE`, default `cpu`).
- **Conversation turn**: a turn `detect()` does not skip today (not a command,
  not empty).

### Behavior

- **S1. One service per identity.** The provider returns the same service
  object for the same identity for the life of the process, and a different
  object for a different identity.
- **S2. The router and the detector use the provider.** With default
  settings their identities are equal, so the process holds one copy of the
  default model. If the router is set to another model or revision, the
  router gets that one and the detector still gets the detector identity.
- **S3. The detector does not depend on the router.** Repetition detection
  works when the router is disabled, and when the router has not yet served a
  query.
- **S4. Loading never runs on the event loop.** The first conversation turn
  that finds the detector's service not loaded starts one background load and
  returns at once. Until that load finishes, turns are stored with no
  repetition data and are not added to the session cache. The first turns of
  the first session after a start can therefore miss a repeat.
- **S5. Once loaded, detection is what the module documents today.** Same
  threshold (0.85), per session, commands skipped, same stored fields. This
  contract changes when the model is available, not what a repeat is.
- **S6. The state is visible.** One info line when the detector's service
  becomes available. One warning, with the error, when its load fails.

### Invariants

- **I1.** A turn is always stored. No outcome of loading or embedding prevents
  or delays the store beyond the embedding call itself.
- **I2.** Correction detection is unaffected by every state of the model.
- **I3.** The revision rules of the model-revision contract (R1 to R5) hold
  unchanged. The provider constructs the service; the constructor still owns
  the pin.
- **I4.** Routing results do not change: the router asks for the same identity
  it builds today.
- **I5.** No service created by this slice is built with `device=None`.
- **I6.** The FAQ port's model (`_content_ops_infrastructure.py`) and
  `scripts/rag_learning.py` are not routed through the provider and are
  unchanged.

### Failure cases

- **F1. The background load fails** (no network on a clean machine, bad cache,
  out of memory). One warning names the error. Turns keep being stored with
  no repetition data. A later conversation turn starts a new load attempt, but
  not sooner than 5 minutes after the failure, so a persistent failure costs
  one attempt and one warning per 5 minutes, not one per turn.
- **F2. Embedding one turn raises.** That turn is stored with no repetition
  data and is not cached; the next turn is tried normally. Logged as today.
- **F3. The router's load fails.** Unchanged for the router. If its identity
  equals the detector identity, the detector sees the same service as not
  loaded and F1's retry rule applies to it.

### Concurrency

- At most one load is in flight per identity. The router's load and the
  detector's background load of the same identity are the same load: the
  second caller waits for, or observes, the first and does not start another.
- `detect()` stays synchronous and is called only from the event loop thread
  (both call sites are coroutines). The session cache is read and written
  only there. The load runs on a worker thread and touches only the service.
- A service becomes visible as loaded only after its model is fully
  constructed, so a turn never embeds with a half-loaded model.
- `router.unload()` has no caller in the application today. Under this
  contract it drops the router's reference and its centroids and does not
  unload a service the provider still hands to others.

### Execution model (R8, AGENTS.md 3k.4)

The surface is in-process only: threads of one Python process. Nothing is
written to disk or shared between processes, so there is no crash-recovery
or redelivery state; a restart begins again at "not requested".

Selected components, all from the standard library; no protocol is written
for this slice and none was rejected:

- **One mutual-exclusion lock around the provider's table of services.** It
  makes "look up the identity, create if absent" one step. Guarantee used:
  mutual exclusion. Invariant it closes: S1, for any number of threads
  asking at once.
- **One mutual-exclusion lock per service, held for the whole of `load()`,**
  with the already-loaded check made inside it. Guarantee used: mutual
  exclusion, and that a waiter proceeds only after the holder releases.
  Invariant it closes: at most one construction of the model per service
  object for every interleaving of callers, whoever they are (router load on
  the event loop or a worker thread, the detector's load thread). A caller
  that arrives during a load blocks until it ends and then sees the loaded
  model or tries itself; it never constructs a second model alongside.
- **A single reference assignment publishes the model,** made after
  construction and after the dimension is read. `is_loaded` is that
  reference being set, so a reader on any thread sees either no model or a
  complete one.

The detector's own state (load in progress, time of last failure) is not a
lock and no invariant above rests on it. It only decides whether to start a
load thread. The load thread writes the failure time before it clears "in
progress", and marks the model loaded before either, so the event-loop
thread reading them in any order between those writes at worst skips one
turn; it cannot start a load inside the 5-minute wait.

Explicit assumptions, not covered by the components:

- `detect()` is called from one thread (the event loop). If it were called
  from several, two load threads could be started for one failure window;
  the per-service lock still allows only one construction at a time, so the
  cost would be one extra attempt, not two models.
- The session cache is touched only by that thread and stays unlocked.
- A load cannot be cancelled: the third-party constructor offers no
  cancellation. The load thread is a daemon thread, so process exit does not
  wait for it.
- The 5-minute wait uses a monotonic clock; wall-clock changes do not move
  it.
- The router blocks its caller while it waits for a load another holder
  started, as it blocks today while it loads its own.

### Review Contract

- Acceptance criteria:
  - C1 (S1). Unit test: two requests for one identity return the same object;
    a different model, revision or device returns another.
  - C2 (S2, I4). Unit test with a stand-in for the third-party
    `sentence_transformers` package: with default settings, after the router
    loads and the detector loads, the package was asked to construct the
    model once, and the router's embedder is the detector's embedder. With
    the router set to another model, the package was asked twice and the
    detector's request names the default model at the pinned revision.
  - C3 (S3). Unit test: router disabled and never loaded; a repeated turn in
    one session is flagged once the detector's load has finished.
  - C4 (S4, I1). Unit test: the stand-in records the thread that constructs
    the model. `detect()` on the first turn returns with no repetition data
    before the load finishes, and the constructing thread is not the calling
    thread. A second turn during the load starts no second load.
  - C5 (S6, F1). Unit test with an injected clock: a failing load logs one
    warning; turns inside 5 minutes start no new attempt; a turn after 5
    minutes starts one; when that attempt succeeds, detection works.
  - C6 (I5). Unit test: every construction the stand-in sees carries a device
    that is not `None`; under default settings it is `cpu`.
  - C7 (S5, real model). `real_packages` test: with no hand-loaded service,
    an exact repeat and a reworded repeat are flagged and an unrelated
    question is not, through `get_quality_detector().detect()`.
  - C8 (I2). The existing correction tests pass unchanged.
  - C9. The fixture at `tests/test_memory_quality.py:327-337` that loads the
    shared service by hand is removed; the repetition tests reach a loaded
    model only through the detector.
- Reachability proof: `detect()` is called from the two turn-store paths
  cited above; C7 runs in the `atlas-real-package-tests` job.
- Affected surfaces: the `memory_quality` metadata on stored user turns
  (repetition fields begin to appear); nightly memory sync, which copies that
  metadata (`atlas_brain/jobs/nightly_memory_sync.py:180-181`); two log
  lines; process memory when the router uses a non-default model.
- Risk areas: product behavior changes from "never flags a repeat" to
  "flags repeats". Nothing in the tree acts on the repetition flag beyond
  storing and logging it (`atlas.py:1462`), so the change is in recorded
  data, not in replies.
- Reviewer rules triggered: R2, R8.

### Restriction review

- restriction: the detector's model is fixed to the default model, not a
  setting | need: the threshold is a constant chosen for cosine scores of
  this model; a setting would let the two drift apart | kept.
- restriction: the detector's device follows the router's device setting and
  is never left to the package | need: the package picks the GPU when one is
  present, and GPU use on this machine is the operator's decision | kept. No
  new setting is added; the existing one already expresses the choice.
- restriction: 5-minute wait between load attempts | need: bounds repeated
  multi-second failures and warnings | kept. No cap on the number of
  attempts: a machine that comes back online recovers without a restart.
- restriction: load at startup instead of on first turn | no need shown; it
  would cost memory in processes that never store a conversation turn | not
  imposed.
- restriction: wait for the load before storing the first turn | no need; it
  would trade a stored turn's latency for one early repetition check | not
  imposed (S4).

### Mechanism

mechanism: one provider keyed by identity, with a per-identity load guard,
used by both holders | strongest available at this owner: the same -- one
owner for the instance makes a second copy unrepresentable for equal
identities, where a convention ("ask the router") depends on the router's
state | justified.

### Closure declarations

- **Holders that go through the provider: CLOSED, ENUMERATED.** Exactly two:
  the intent router and the detector. The device resolver reaches the same
  object through the router and is unchanged.
- **Other constructions of the service: OPEN, DERIVED.** Any module can still
  construct `SentenceTransformerEmbedding` directly (today: the FAQ port and
  `scripts/rag_learning.py`). They keep their own instance and the
  constructor's revision rule; this contract makes no claim about them
  beyond I6.
- **Detector states: CLOSED, ENUMERATED.** not requested, loading, loaded,
  failed (waiting), failed (retry due). Each has one defined result for a
  conversation turn: start load and skip; skip; detect; skip; start load and
  skip.

### Boundary-change enumeration

None. No admission rule, validator or setting is added.

### Deployed-config probing

Before merge of the implementation: read
`ATLAS_INTENT_ROUTER_EMBEDDING_MODEL`, `..._REVISION` and `..._DEVICE` as the
`atlas-api` unit sees them (names and whether set, not secret values). If the
model and revision are unset, the deployed process will hold one copy. If
either is set, it will hold two; say so in the PR.

### Files touched

- `plans/PR-Embedding-Shared-Service-Contract.md`

## Mechanism

A contract document. The implementation it describes is expected to touch
`atlas_brain/services/embedding/sentence_transformer.py`,
`atlas_brain/services/intent_router.py`, `atlas_brain/memory/quality.py` and
`tests/test_memory_quality.py`, plus a new plan.

## Intentional

- **Load on first conversation turn, in the background.** The cost is a few
  missed checks right after a start (S4); the gain is no startup cost for
  processes that never converse and no stall on the event loop.
- **Sharing is by identity, not by asking the router.** The device resolver's
  approach works only while the router is loaded, which is the dependency
  this slice removes for the detector.
- **No change to what counts as a repeat.** Turning the feature on and tuning
  it are separate decisions.

## Deferred

- Routing the FAQ port's model through the provider. Its identity also
  includes `local_files_only`; separate slice if wanted.
- Making the repetition threshold or model a setting.
- Acting on the repetition flag in replies or retrieval.
- `graphiti-wrapper` model revision.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- Every code claim above was read from the tree at `da2592437` and carries its
  file and line.
- The log counts were read from the `atlas-api` user unit's journal on
  2026-12-29 (local), 14-day window.
- Not measured here: the cost of one embedding call. The module's comment
  says 1 to 3 ms; C4 covers loading, not embedding time.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Embedding-Shared-Service-Contract.md` | 302 |
| **Total** | **302** |
