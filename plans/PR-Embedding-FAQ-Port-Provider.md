# PR-Embedding-FAQ-Port-Provider

## Why this slice exists

Implements `plans/PR-Embedding-FAQ-Port-Provider-Contract.md` (P1 to P5),
accepted by the operator on 2026-12-30. The Content Ops FAQ embedding port
was the last application code that built its own embedding service and kept
it in its own module-level variable, outside the shared provider.

Diff-budget override: the code change is small (39 lines added, 60 removed across three files); the tests are 278 lines because each of the contract's criteria is its own test against the real port, service, provider and FAQ builder, and the plan is the rest.

### Problem-derived contract

- Root cause: the provider could not express "files on disk only", so the
  one holder that needs that policy went around it and kept a private,
  unlocked cache.
- Correct fix must touch/change: the provider (the load policy becomes the
  fourth part of the identity) and the FAQ port's builder (ask the provider;
  drop the module variable, the direct construction and the factory
  argument).
- Must not change: the FAQ model, revision, device and offline policy; the
  constructor's pin rule; what the router and the detector get; when the
  model loads; the FAQ builder in the extracted package.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 5

1. `atlas_brain/services/embedding/sentence_transformer.py` --
   `get_embedding_service` gains `local_files_only=False` and keys the
   table on (model name, revision, device, load policy).
   Its `numpy` import becomes annotation-only (see Intentional).
2. `atlas_brain/_content_ops_infrastructure.py` --
   `build_content_ops_faq_embedding_port()` takes no argument and returns an
   adapter over the provider's service for the FAQ identity. The module
   variable `_CONTENT_OPS_FAQ_EMBEDDING_PORT` is gone.
3. `tests/test_embedding_faq_port_provider.py` (new) -- C1 to C7, and the
   import of settings and the provider where numpy is not installed.
4. `tests/test_atlas_content_ops_infrastructure.py` -- the test that passed
   a fake service class and asserted on its arguments is removed (C9), with
   the four imports only it used.

### Execution model (R8, AGENTS.md 3k.4)

As the contract states it; this PR adds no component. In-process threads
only, nothing durable. Both components are standard library and were chosen
by the shared-service slice:

- `_services_lock` (a `threading.Lock`) around the provider's table:
  lookup-or-create is one step. The key grows by one value; the protected
  step is unchanged. Closes P1 and P2 for any number of callers.
- `SentenceTransformerEmbedding._load_lock`, held for the whole of `load()`
  with the already-loaded check inside it: at most one construction per
  service for every interleaving.

The unlocked module variable is removed, so nothing rests on it. Assumptions
outside the components: a load cannot be cancelled, and the adapter holds no
state of its own.

### Review Contract

- Acceptance criteria (ids are the contract's):
  - C1. `test_the_same_four_values_are_the_same_service`,
    `test_a_request_that_differs_only_in_load_policy_is_another_service`,
    `test_an_unnamed_load_policy_means_the_load_may_fetch`.
  - C2. `test_two_ports_embed_through_one_offline_model`.
  - C3. `test_the_service_behind_the_port_is_the_providers`.
  - C4. `test_many_threads_building_and_embedding_construct_one_model`.
  - C5. `test_the_detector_and_the_faq_port_each_load_their_own_model`.
  - C6. `test_a_model_that_is_not_on_disk_leaves_the_faq_as_if_there_were_no_port`,
    `test_rows_the_model_places_close_together_are_merged`.
  - C7. `test_building_the_port_loads_nothing`.
  - C8. `tests/test_embedding_shared_service.py` and
    `tests/test_embedding_model_revision.py` are not edited and pass.
  - C9. `test_content_ops_faq_embedding_factory_pins_mxbai_offline_model`
    is removed; no test passes a service factory.
  - C10. `test_content_ops_api_route_gates_pinned_faq_embedding_factory` is
    not edited and passes.
- Reachability proof: `atlas_brain/api/__init__.py:267-270` is the only
  application caller of the builder, behind the booster flag; it already
  calls it with no argument.
- Affected surfaces: `get_embedding_service`'s signature (one new keyword;
  existing callers are unchanged) and the builder's signature (one argument
  removed; its only user was the removed test).
- Risk areas: none in recorded data or replies. With the booster flag off
  the deployed process never reaches the changed builder.
- Not covered: the real mxbai model. It is not in this machine's cache and
  the real-package job would have to download it; the stand-in sits at the
  third-party boundary this slice touches.
- Reviewer rules triggered: R2, R8.

### Closure declarations

- **Holders that go through the provider: CLOSED, ENUMERATED.** The intent
  router, the repetition detector, the FAQ port.
- **Other constructions of the service class: OPEN, DERIVED.** In the
  application tree only the provider constructs it after this PR;
  `scripts/rag_learning.py:42` still does and is unchanged.
- **Identity values: CLOSED, ENUMERATED.** Model name, revision, device,
  load policy. The constructor takes no other argument.

### Boundary-change enumeration

None. The provider's device rule is unchanged, and the load policy is not
validated beyond the constructor's existing `bool(...)`.

### Deployed-config probing

Read on 2026-12-30, names only: neither environment file of the `atlas-api`
user unit, nor the unit's own environment, sets
`ATLAS_CONTENT_OPS_FAQ_EMBEDDING_BOOSTER_ENABLED`. The flag defaults to
false, so the deployed process builds no FAQ port and constructs nothing
from this PR. The hub cache on this machine has no mxbai model, so turning
the flag on here would leave the booster skipped until the model is cached.

### Files touched

- `atlas_brain/_content_ops_infrastructure.py`
- `atlas_brain/services/embedding/sentence_transformer.py`
- `plans/PR-Embedding-FAQ-Port-Provider.md`
- `tests/test_atlas_content_ops_infrastructure.py`
- `tests/test_embedding_faq_port_provider.py`

## Mechanism

The provider builds a candidate service from the four values, reads the
identity back from it (so the constructor's pin rule and `bool(...)` decide
the key), and returns `setdefault(identity, candidate)` under the table's
lock. The FAQ builder calls the provider with the three FAQ constants and
`local_files_only=True` and wraps the result in the existing adapter. A new
adapter object is returned each call; it has no state, and the service
behind it is the one the provider holds.

mechanism: a keyed table whose key includes the load policy | strongest
available at this owner: the same; a second service for one identity is
unrepresentable | justified.

## Intentional

- **Load policy in the identity.** One object has one load policy; a shared
  object would let the first caller decide whether the other's load may use
  the network.
- **The factory argument is removed.** Kept, it stays a path around the
  provider. Tests now replace the third-party package instead.
- **The port object is not cached.** Only the service must be single.
- **The new tests carry their own small stand-in package** instead of
  importing the one in `tests/test_embedding_shared_service.py`, so that
  file stays unedited (C8) and the FAQ tests can place texts close together.
- **The new test file is named with the embedding tests,** next to
  `tests/test_embedding_shared_service.py`: it tests the provider and its
  third holder, and runs in the unit gate like its siblings.

- **`numpy` is imported for annotations only in the embedding module.**
  Since #2603 `atlas_brain/config.py` imports that module for the default
  model's name, and the module imported `numpy` at the top, so settings
  could not be imported where `numpy` is absent. The `extracted-checks` CI
  job is such a place; it runs only when Content Ops paths change, and this
  PR is the first to trigger it since. The module uses `numpy` in three
  annotations and nowhere else, so the import moves under `TYPE_CHECKING`.
  Fixed here because it is the same file and the job blocks this PR.

## Deferred

- The FAQ model's first load runs on the event loop
  (`ticket_faq_markdown.py:661` inside `async def generate`); to be fixed in
  the FAQ service's call path before the booster flag is turned on.
- A failed FAQ load is retried on every run with no wait, and the booster
  swallows the error.
- Making the repetition threshold or model a setting.
- Acting on the repetition flag in replies or retrieval.
- `graphiti-wrapper` model revision.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- The new file with `tests/test_embedding_shared_service.py`,
  `tests/test_embedding_model_revision.py`,
  `tests/test_atlas_content_ops_infrastructure.py`,
  `tests/test_atlas_content_ops_execution_services.py`,
  `tests/test_extracted_ticket_faq_markdown.py`,
  `tests/test_resolution_audit_s5_clustering_spike.py` and
  `tests/test_memory_quality.py` in the ordinary run, with the database port
  pointed away from the live database and no GPU visible.
- The new file five times in a row, for the threaded test.
- With `numpy` made unimportable, `import atlas_brain.config` failed before
  the change and succeeds after it; the new subprocess test holds that.
- Three mutations, each restored afterwards and each failing at least two
  new tests: load policy left out of the identity; the port constructs its
  own service; the port allows the network.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/_content_ops_infrastructure.py` | 42 |
| `atlas_brain/services/embedding/sentence_transformer.py` | 37 |
| `plans/PR-Embedding-FAQ-Port-Provider.md` | 204 |
| `tests/test_atlas_content_ops_infrastructure.py` | 29 |
| `tests/test_embedding_faq_port_provider.py` | 307 |
| **Total** | **619** |
