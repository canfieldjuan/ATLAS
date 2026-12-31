# PR-Embedding-FAQ-Port-Provider-Contract

## Why this slice exists

Deferred from #2604 and #2605. Those slices gave the process one owner for
embedding services: a provider that returns one service per identity. The
Content Ops FAQ embedding port was left out. It still builds its own service
and keeps it in its own module-level variable, so the process has two places
that decide "is there already a service for this model".

This document is the contract only. It changes no code. Implementation starts
after the operator accepts it.

### Problem-derived contract

What the code does today (read from the tree at `0e128666c`):

- `atlas_brain/_content_ops_infrastructure.py:48-50` -- the FAQ port's model
  is `mixedbread-ai/mxbai-embed-large-v1` at a pinned revision on `cpu`. It
  is not the default model, so it never shares weights with the intent router
  or the repetition detector.
- `:183` and `:202-210` -- with no factory argument,
  `build_content_ops_faq_embedding_port` constructs
  `SentenceTransformerEmbedding` directly, with `local_files_only=True`, and
  stores the port in the module variable `_CONTENT_OPS_FAQ_EMBEDDING_PORT`.
  The "is it already built" check and the assignment are not under a lock.
- `:199-200` -- with an `embedding_service_factory` argument it calls that
  factory instead and caches nothing. No application code passes one; the
  only caller that does is a test
  (`tests/test_atlas_content_ops_infrastructure.py:174-196`), which passes a
  fake class and asserts on the keyword arguments the fake received.
- `atlas_brain/services/embedding/sentence_transformer.py:161-183` -- the
  provider's identity is (model name, revision, device). It has no
  `local_files_only` argument, so it cannot return a service that refuses
  the network. This is why the FAQ port could not simply be pointed at it.
- `atlas_brain/api/__init__.py:267-270` -- the port is built only when
  `ATLAS_CONTENT_OPS_FAQ_EMBEDDING_BOOSTER_ENABLED` is true
  (`atlas_brain/config.py:5248-5255`, default false).
- `extracted_content_pipeline/ticket_faq_markdown.py:1266-1270` -- the
  booster calls `embed_texts` and, on any exception, returns without
  merging. `:661` calls the builder inline from `async def generate`
  (`:577`), so the model's first load runs on the event loop.

Observed on this machine on 2026-12-30: the flag's name does not appear in
the service's environment file, and the hub cache directory
(`~/.cache/huggingface/hub`) has no `mxbai` entry. So the deployed process
builds no FAQ port today, and turning the flag on here would leave the
booster off until the model is in the cache.

What a correct fix must do, derived from the problem alone:

1. Leave one owner for "the service for this identity" in the process.
2. Keep the FAQ port's guarantee that its load never uses the network.
3. Not let a request that allows the network and a request that refuses it
   resolve to one object, because one object has one load policy and the
   first caller would decide it for the other.
4. Not change FAQ results: same model, revision, device and normalisation.
5. Not change what the router and the detector get.
6. Test with the real port, service and provider, replacing only the
   third-party package.

A fix that only passes `get_embedding_service` as the factory fails 2: the
provider has no way to carry the offline flag. A fix that adds the flag as a
constructor argument outside the identity fails 3.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 1

1. `plans/PR-Embedding-FAQ-Port-Provider-Contract.md` (this file).

### Terms

- **Provider**, **default model**, **pinned revision**, **detector
  identity**: as defined by `plans/PR-Embedding-Shared-Service-Contract.md`.
- **Load policy**: whether a load may fetch from the network
  (`local_files_only` false) or must use files already on disk (true).
- **Embedder identity** (redefined here): the four values (model name,
  revision, device, load policy), after the constructor's revision rule has
  been applied.
- **FAQ identity**: (`CONTENT_OPS_FAQ_EMBEDDING_MODEL`,
  `CONTENT_OPS_FAQ_EMBEDDING_REVISION`, `CONTENT_OPS_FAQ_EMBEDDING_DEVICE`,
  files on disk only).
- **FAQ port**: the object `build_content_ops_faq_embedding_port` returns.

### Behavior

- **P1. Load policy is part of the identity.** The provider accepts the load
  policy, default "may fetch". Two requests equal in all four values return
  the same service; requests that differ in any one, including only the load
  policy, return different services.
- **P2. The FAQ port's service comes from the provider.** Every FAQ port is
  an adapter over the provider's service for the FAQ identity. The module
  variable and the direct construction are removed. Building the port any
  number of times in one process yields one service and at most one model in
  memory.
- **P3. The FAQ load never uses the network.** Every construction of the FAQ
  model by the third-party package carries `local_files_only=True`, the
  pinned revision and device `cpu`. Unchanged from today.
- **P4. One way to obtain the service.** The `embedding_service_factory`
  argument is removed. Tests replace the third-party package, not the
  service.
- **P5. The router and the detector are unchanged.** They do not name a load
  policy and get the default, so their identities and objects are the ones
  they get today.

### Invariants

- **I1.** S1 to S6 of the shared-service contract hold with "identity" read
  as the four-value identity.
- **I2.** R1 to R5 of the model-revision contract hold. The constructor
  still owns the pin; the FAQ model is not the default model, so the default
  pin is never applied to it.
- **I3.** FAQ output is unchanged for every input: the port calls the same
  `embed_batch`, on the same model, revision and device.
- **I4.** With the flag off, the provider is not asked for the FAQ identity
  and nothing is constructed.
- **I5.** No service created by this slice is built with `device=None`.
- **I6.** Building the port does not load the model. The load still happens
  on the first `embed_texts` call.

### Failure cases

- **F1. The FAQ model is not on disk** (the state of this machine today).
  The load raises, the service logs its existing error line, `embed_texts`
  raises, and the booster returns without merging, so the FAQ is built as if
  the flag were off. Each later run tries the load again. Unchanged from
  today; not measured here: how long one failed offline attempt takes.
- **F2. The load fails for another reason** (corrupt cache, out of memory).
  Same as F1.
- **F3. The provider is asked with no device.** It raises, as today. The FAQ
  identity always names `cpu`, so the port cannot reach this.

### Concurrency

- Any number of threads building the port at once get adapters over one
  service. Today two threads that both find the module variable empty can
  each construct a service, and each would later load its own copy of the
  model.
- At most one construction of the FAQ model is in flight; a second caller of
  `embed_texts` during a load waits for it and does not start another.
- A load runs on the thread that first calls `embed_texts`. Today that is
  the event loop. This slice does not move it (see Deferred).

### Execution model (R8, AGENTS.md 3k.4)

The surface is in-process only: threads of one Python process. Nothing is
written to disk or shared between processes.

No component is added. The slice reuses the two the shared-service contract
selected, and relies on the same guarantees:

- **The provider's lock around its table of services.** Guarantee used:
  mutual exclusion over "look up the identity, create if absent". Invariant
  it closes: P1 and P2 for any number of threads. The table's key grows from
  three values to four; the lock and the step it protects do not change.
- **The per-service lock held for the whole of `load()`,** with the
  already-loaded check inside it. Invariant it closes: at most one
  construction per service object for every interleaving of callers.

The unlocked module variable is removed, so no invariant rests on it.

Explicit assumptions, not covered by the components:

- A load cannot be cancelled; the third-party constructor offers no
  cancellation.
- The adapter holds no state of its own, so separate adapter objects over
  one service need no coordination.

### Review Contract

- Acceptance criteria:
  - C1 (P1). Unit test on the provider: equal four values return the same
    object; a request that differs only in load policy returns another; an
    unnamed load policy equals "may fetch".
  - C2 (P2, P3). Unit test with a stand-in for the third-party
    `sentence_transformers` package: build the port twice and embed through
    both. The package was asked to construct one model, named
    `CONTENT_OPS_FAQ_EMBEDDING_MODEL`, with `local_files_only=True`, the
    pinned FAQ revision and device `cpu`. The vectors come back as tuples of
    floats in input order.
  - C3 (P2). Unit test: the service behind the port is the object the
    provider returns for the FAQ identity.
  - C4 (concurrency). Unit test: several threads build the port and embed
    while the stand-in holds the first construction open. The package saw
    one construction.
  - C5 (P5, I1). Unit test: in one process, the detector loads and the FAQ
    port embeds. The package saw two constructions; the detector's names the
    default model at the pinned revision with `local_files_only=False`, the
    FAQ port's is as in C2.
  - C6 (F1, I3). Unit test through the real `build_ticket_faq_markdown`:
    with the stand-in failing every construction, the result with the port
    equals the result with no port. With the stand-in working, rows the
    stand-in places close together are merged.
  - C7 (I6). Unit test: after building the port and before any
    `embed_texts`, the package saw no construction.
  - C8 (I1, I2). `tests/test_embedding_shared_service.py` and
    `tests/test_embedding_model_revision.py` pass unchanged.
  - C9 (P4). The test at
    `tests/test_atlas_content_ops_infrastructure.py:174-196`, which asserts
    on a fake service's arguments, is replaced by C2. No test passes a
    service factory.
  - C10 (I4). The existing wiring test
    (`tests/test_atlas_content_ops_execution_services.py:736-775`) passes
    unchanged.
- Reachability proof: `atlas_brain/api/__init__.py:267-270` is the only
  application caller of `build_content_ops_faq_embedding_port`, behind the
  flag.
- Affected surfaces: the provider's signature (one new keyword argument);
  `build_content_ops_faq_embedding_port`'s signature (one argument removed);
  nothing a deployed process does while the flag is off.
- Risk areas: none in recorded data or replies. The FAQ booster's merging is
  not changed, and it is off in the deployed configuration.
- Not covered: a test against the real mxbai model. It is not in this
  machine's cache, and the `atlas-real-package-tests` job would have to
  download it. The stand-in sits at the third-party boundary, which is the
  boundary this slice touches.
- Reviewer rules triggered: R2, R8.

### Restriction review

- restriction: the FAQ load refuses the network | need: existing behavior of
  the FAQ port, stated in its docstring and test as the "pinned offline"
  model; whether production loads in general should refuse the network is a
  separate, deferred decision | kept, unchanged.
- restriction: an offline request and an online request for the same model
  never share a service | need: one object has one load policy, so sharing
  would let the first caller decide whether the other's load may use the
  network | kept. Cost: two copies in memory if both policies are ever asked
  for one model. No holder does that today.
- restriction: tests can no longer inject a service factory | need: a second
  way to obtain the service is the thing this slice removes; the replacement
  seam (the third-party package) covers more real code | kept.
- restriction: making the FAQ model, revision or device a setting | no need
  shown; the constants stay constants | not imposed.

### Mechanism

mechanism: the load policy becomes part of the provider's key, and the FAQ
port asks the provider | strongest available at this owner: the same -- a
single keyed table makes a second service for one identity unrepresentable,
where a second module-level cache depends on every caller using it | justified.

### Closure declarations

- **Holders that go through the provider: CLOSED, ENUMERATED.** Exactly
  three after this slice: the intent router, the detector, the FAQ port. The
  device resolver still reaches the router's object through the router.
- **Other constructions of the service: OPEN, DERIVED.** Any module can
  still construct `SentenceTransformerEmbedding` directly. In the
  application tree after this slice only the provider does;
  `scripts/rag_learning.py:42` does and is unchanged.
- **Identity values: CLOSED, ENUMERATED.** Four: model name, revision,
  device, load policy. `SentenceTransformerEmbedding` takes no other
  argument that changes what is loaded or how.

### Boundary-change enumeration

None. No admission rule, validator or setting is added.

### Deployed-config probing

Before merge of the implementation: read whether
`ATLAS_CONTENT_OPS_FAQ_EMBEDDING_BOOSTER_ENABLED` is set as the `atlas-api`
unit sees it (name and whether set). If unset or false, the deployed process
constructs nothing from this slice. If true, check the hub cache for the
mxbai model at the pinned revision and say in the PR whether the booster can
load.

### Files touched

- `plans/PR-Embedding-FAQ-Port-Provider-Contract.md`

## Mechanism

A contract document. The implementation it describes is expected to touch
`atlas_brain/services/embedding/sentence_transformer.py`,
`atlas_brain/_content_ops_infrastructure.py`,
`tests/test_atlas_content_ops_infrastructure.py` and one test file for C1
and C3 to C7, plus a new plan.

## Intentional

- **Load policy in the identity, not a mutable property of a shared
  service.** See the restriction review.
- **The factory argument is removed, not kept beside the provider.** Kept,
  it would remain a path that skips the provider.
- **The port object is not cached.** It has no state; the service behind it
  is what must be single, and the provider guarantees that.
- **No change to when the model loads.** Building the port stays free; the
  first embedding pays.

## Deferred

- **The FAQ model's first load runs on the event loop**
  (`ticket_faq_markdown.py:661` inside `async def generate`). A model of
  this size would stall every request while it loads. The fix belongs to the
  FAQ service's call path, not to the provider; it should be done before the
  flag is turned on.
- **A failed FAQ load is retried on every run with no wait**, and the
  booster swallows the error (`ticket_faq_markdown.py:1266-1270`); the only
  trace is the service's error line.
- Making the repetition threshold or model a setting.
- Acting on the repetition flag in replies or retrieval.
- `graphiti-wrapper` model revision.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- Every code claim above was read from the tree at `0e128666c` and carries
  its file and line.
- The flag's absence was checked by name in the service's environment file,
  and the cache by listing `~/.cache/huggingface/hub`, on 2026-12-30.
- Not measured: load time or memory of the mxbai model, and the duration of
  a failed offline load.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Embedding-FAQ-Port-Provider-Contract.md` | 326 |
| **Total** | **326** |
