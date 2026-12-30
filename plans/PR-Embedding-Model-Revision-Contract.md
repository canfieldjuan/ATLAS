# PR-Embedding-Model-Revision-Contract

## Why this slice exists

Deferred from #2601. Atlas loads the sentence-transformers model
`all-MiniLM-L6-v2` by name only. A name resolves to whatever the model hub
serves as its latest revision on the day a machine first downloads it, so two
machines, or one machine before and after its cache is cleared, can run
different weights with no change in this repository.

This document is the contract only. It changes no code. Implementation starts
after the operator accepts it.

### Problem-derived contract

What the code does today (read from the tree at `1e09295de`):

- `atlas_brain/services/embedding/sentence_transformer.py:22-34` -- the
  service takes `model_name` (default `all-MiniLM-L6-v2`), `revision` (default
  `None`) and `local_files_only` (default `False`). Line 60 passes `revision`
  to the package only when it is not `None`.
- `atlas_brain/services/intent_router.py:611-614` and `:657-660` -- the intent
  router builds its own service from `IntentRouterConfig.embedding_model` and
  `embedding_device`. It passes no revision.
- `atlas_brain/services/embedding/sentence_transformer.py:138-143` --
  `get_embedding_service()` builds the shared service with every default. No
  revision.
- `atlas_brain/config.py:1752-1755` -- the only setting is the model name.
  There is no revision setting.
- `atlas_brain/_content_ops_infrastructure.py:48-50,194-198` -- the FAQ
  clustering port is already pinned: a model, a 40-character revision and
  `local_files_only=True`. It is the precedent and is not changed here.

Root cause: the default model's identity is half-stated. The name is in the
code; the revision is left to the hub.

Why it matters: the router compares a query embedding against route centroids
with a fixed threshold (`intent_router.py:721`), and repetition detection uses
a fixed similarity threshold. Both thresholds were tuned against one set of
weights. Different weights move scores against thresholds that did not move.

A correct fix must: state the revision next to the model name, once, and make
every load of that model use it.

Must not change: the FAQ clustering port, route definitions, any threshold,
whether a load may reach the network, `graphiti-wrapper`.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 1

1. `plans/PR-Embedding-Model-Revision-Contract.md` (this file).

### Terms

- **Default model**: `all-MiniLM-L6-v2`.
- **Pinned revision**: one full 40-character commit id of the default model on
  the model hub. Proposed value: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`,
  the snapshot in this machine's model cache, which is what the running
  service and the local real-model test runs have used.
- **Load site**: a place that constructs `SentenceTransformerEmbedding`.

### Behavior

- **R1 One statement of identity.** The embedding module defines the default
  model name and the pinned revision as two constants, side by side. No other
  file repeats either value. `IntentRouterConfig.embedding_model` takes its
  default from the constant.
- **R2 The default model always loads at the pinned revision.** A service
  built for the default model with no revision given loads the pinned
  revision. The rule lives in the service constructor, so it holds for every
  load site, listed or not (see Closure declarations).
- **R3 A new optional setting carries the revision for a different model.**
  `ATLAS_INTENT_ROUTER_EMBEDDING_REVISION`, unset by default. When set, the
  router loads that revision, for any model name, the default included.
- **R4 A different model with no revision still loads.** It loads by name, as
  today, and the router logs one warning at load that names the model and says
  no revision is pinned.
- **R5 The loaded revision is logged.** The service's existing "loading" log
  line includes the revision, or the word `unpinned`.

### Invariants

- I1. An explicit revision given by a caller is never replaced by the pinned
  one.
- I2. The pinned revision is never applied to a model other than the default
  model.
- I3. The FAQ clustering port's model, revision and `local_files_only=True`
  are untouched.
- I4. `local_files_only` keeps its current default and meaning at every load
  site.

### Failure cases

- F1. The pinned revision is not in the local cache and the hub cannot be
  reached: `load()` raises, as an uncached model does today. No fall back to
  another revision.
- F2. The setting names a revision the hub does not have: `load()` raises. No
  fall back.
- F3. The setting is not a 40-character lowercase hex string: settings
  validation fails at startup. A branch or tag name moves, so it is not a pin.

### Concurrency

No new shared state. The two constants are immutable. Load order and locking
are unchanged.

### Review Contract

- Acceptance criteria:
  - C1 (R1). One definition of each constant; `grep` finds the revision value
    in one Python file.
  - C2 (R2). Unit test: with a stand-in for the third-party
    `sentence_transformers` package, a default service asks the package for
    the pinned revision, and so does the router's service under default
    settings.
  - C3 (R2, real model). `real_packages` test: the default service loads and
    embeds at the pinned revision. Negative proof: the same model with a
    made-up 40-character revision fails to load, which shows the revision
    reaches the hub client and is not ignored.
  - C4 (R3, I1). Unit test: a caller-given revision, and the setting, each
    reach the package unchanged for the default model and for another model.
  - C5 (R4, I2). Unit test: another model with no revision is requested with
    no revision and the warning is logged once.
  - C6 (F3). Settings test, both sides: a 40-character lowercase hex value is
    accepted; a branch name, a short hash, an uppercase hash, the empty
    string, and a valid value followed by a newline are rejected.
  - C7 (I3). The existing FAQ port tests pass unchanged.
- Reachability proof: the router is loaded by the running service; C3 runs in
  the `atlas-real-package-tests` job, which already triggers on
  `atlas_brain/services/embedding/**`.
- Affected surfaces: intent routing and repetition detection inputs; one new
  setting; one log line.
- Risk areas: a machine whose cache holds a different revision downloads the
  pinned one on first load after deploy. See Deployed-config probing.
- Reviewer rules triggered: R2, R9 (C6 is a guard).

### Restriction review

- restriction: revision must be a full commit id (F3) | need: a tag or branch
  can be moved on the hub, which is the problem this slice removes | kept.
- restriction: a different model must carry a revision | no need shown; it
  would block trying another model for a setting most deployments never
  touch | not imposed (R4 warns instead).
- restriction: loads must be offline (`local_files_only=True`) | not needed
  for a stable identity, and it would break first start on a clean machine |
  not imposed (I4).

### Mechanism

mechanism: constants plus a default in the service constructor, and a
validated setting | strongest available at this owner: the same -- a typed
setting with a full-match pattern is the validator at the owner | justified.

### Closure declarations

- **Load sites: OPEN, DERIVED.** Any module can construct the service, so the
  list below is a sample, not the boundary. Coverage does not depend on the
  list: R2 is applied inside `SentenceTransformerEmbedding.__init__`, the one
  place every load site goes through.
  - Load sites on `1e09295de`, found with
    `grep -rn "SentenceTransformerEmbedding(" atlas_brain extracted_* scripts`:
    - `atlas_brain/services/intent_router.py:611` and `:657` -- default model
      unless the setting names another; R2, R3, R4.
    - `atlas_brain/services/embedding/sentence_transformer.py:142` -- default
      model; R2.
    - `scripts/rag_learning.py:42` -- default model; R2. No change to the
      script is needed.
    - `atlas_brain/_content_ops_infrastructure.py:208` -- another model with
      its own revision; I1 and I3, unchanged.
  - An unlisted or future load site: the default model with no revision gets
    the pin (R2); a revision it gives is kept (I1); another model with no
    revision loads by name (I2). The R4 warning is logged by the router only,
    since only the router's model comes from a setting.
  - Not a load site of this service: `graphiti-wrapper` calls the
    third-party class directly (see Deferred).
- **Accepted revision values: CLOSED, DERIVED.** Exactly the strings that
  fully match 40 lowercase hex characters, decided by one validator on the
  setting. Everything else is rejected at startup (F3).

### Boundary-change enumeration

One new admission rule: the revision setting's format (F3, C6).

### Deployed-config probing

Before merge of the implementation: read the snapshot id in the model cache of
the machine that runs `atlas-api`. If it equals the pinned revision, deploy
needs no download. If it differs, the first load after deploy downloads the
pinned revision; say so in the PR.

### Files touched

- `plans/PR-Embedding-Model-Revision-Contract.md`

## Mechanism

A contract document. The implementation it describes is expected to touch
`atlas_brain/services/embedding/sentence_transformer.py`,
`atlas_brain/services/intent_router.py`, `atlas_brain/config.py` and tests.

## Intentional

- **Pin in code, not only in a setting.** The identity of the default model is
  part of the build, like a package version, so every checkout agrees without
  configuration.
- **The pin is the revision already in use here,** so accepting it changes no
  score on this machine.
- **No offline requirement.** That is a separate decision about network use.

## Deferred

- Found while reading, not fixed here: nothing loads the shared service.
  `atlas_brain/memory/quality.py:136-145` uses it only when it is already
  loaded, and its only other reference is its own definition; the router
  loads a private instance. So repetition detection appears to get no
  embedder in the running service. Follow-up: its own contract, since turning
  it on changes product behavior.
- `graphiti-wrapper/embedders/transformers_embedder.py:74-78` loads its model
  by name with `trust_remote_code=True` and no revision. Separate service,
  separate slice.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- Every code claim above was read from the tree at `1e09295de` and carries its
  file and line.
- The proposed revision was read from this machine's model cache
  (`snapshots/` and `refs/main` both name it).
- The installed sentence-transformers accepts `revision` and
  `local_files_only` (read from its constructor signature).

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Embedding-Model-Revision-Contract.md` | 242 |
| **Total** | **242** |
