# PR-Embedding-FAQ-Load-Off-Loop-Contract

## Why this slice exists

Deferred from #2606 and #2607. With the booster flag on, a FAQ run loads and
runs a large embedding model on the event loop, and a failure of that model
leaves no trace in the run. Both must be fixed before the flag is turned on.

This document is the contract only. It changes no code. Implementation starts
after the operator accepts it.

### Problem-derived contract

Read from the code on `main` at `a48a5e050`:

- `TicketFAQMarkdownService.generate` is a coroutine
  (`extracted_content_pipeline/ticket_faq_markdown.py:577`). It calls
  `build_ticket_faq_markdown(...)` directly (`:661`), with no worker thread.
- With a port present, that build calls `embedding_port.embed_texts(...)`
  (`:1268`). Through the host adapter this is
  `SentenceTransformerEmbedding.embed_batch`, which loads the model on first
  use and then encodes on the CPU
  (`atlas_brain/_content_ops_infrastructure.py:178`,
  `atlas_brain/services/embedding/sentence_transformer.py:124-141`).
- So the load and every encode run on the event loop. While they run, no
  other request, webhook or scheduled coroutine in the process makes
  progress. This is true of every run, not only the first: the encode is on
  the loop each time.
- The booster catches every exception and returns (`:1269-1270`). It writes
  no log line and adds nothing to the result. A load failure logs one error
  line in the service (`sentence_transformer.py:99`); an encode failure logs
  nothing. A run whose booster failed is indistinguishable from a run with
  no port.
- A failed load leaves the service unloaded, so each later run tries the
  load again. Nothing waits between attempts.
- The FAQ deflection report reaches the same code through the same service
  (`extracted_content_pipeline/faq_deflection_report.py:1706`).
- Five scripts call `build_ticket_faq_markdown` synchronously, outside any
  event loop. None passes a port.

Root cause: the port's work is blocking, the only caller that passes a port
is a coroutine, and nothing between them moves the work off the loop or
reports its failure.

Correct fix must touch/change: the FAQ service's `generate` (where the
blocking call meets the loop) and the host adapter (where a failure can be
named, because the extracted package has no knowledge of the model).

Must not change: what the FAQ build returns for a given input and port; the
build when no port is given; the synchronous `build_ticket_faq_markdown`
function and the scripts that call it; the provider, the service class, the
FAQ model, revision, device and offline policy; the booster flag.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 1

This PR adds this document only.

### Terms

- **FAQ run**: one call of `TicketFAQMarkdownService.generate`, directly or
  through the deflection report service.
- **Port**: the embedding port the run resolves, from its argument or the
  service's config. The deployed process has one only when the booster flag
  is on.
- **Embed call**: one call of the port's `embed_texts`. A run makes at most
  one per call of the booster.

### Behavior

- **L1. A FAQ run with a port never runs the model on the event loop.** The
  whole build runs in a worker thread and the coroutine awaits it. The load
  and the encode are both off the loop.
- **L2. A FAQ run with no port is unchanged.** It builds on the calling
  thread exactly as today. The deployed process, with the flag off, takes
  this path.
- **L3. A run waits for the model.** The run does not return until the build
  has finished, with the model's result or with its failure. The same input
  therefore gives the same FAQ whether the model was already loaded or not.
  There is no "skip the booster while the model loads" state.
- **L4. The result is what the build returns today.** Same items, same
  merges, same checks and warnings, for the same input and port.
- **L5. A failed embed call is visible.** The host adapter logs one warning
  per failed embed call, naming the model and the error, and raises the error
  as it does today. The booster still treats a raised error as "no merges
  from embeddings", so the run completes.
- **L6. A failed load is retried by the next run, with no wait.** This is
  today's behavior and it stays. Once the files are on disk, the next run
  uses them; no restart and no timer is needed.

### Invariants

- **I1.** A FAQ run always returns a result or raises what the build raises
  today. No outcome of loading or encoding turns a run into an error.
- **I2.** With a port whose every embed call fails, the result equals the
  result with no port.
- **I3.** The draft is saved after the build returns, on the event loop, as
  today. The worker thread touches no database connection.
- **I4.** At most one embed call runs at a time on the FAQ service's model.
  A second run's embed call waits for the first.
- **I5.** The provider, the service class and the router's and detector's
  use of them are not edited.
- **I6.** `build_ticket_faq_markdown` stays a synchronous function with the
  same signature.

### Failure cases

- **F1. The model's files are not on disk** (the FAQ model loads offline).
  The load fails quickly. One error line from the service and one warning
  from the adapter. The run completes with no embedding merges (I2). The
  next run tries again (L6).
- **F2. The load fails for another reason** (bad cache, out of memory). As
  F1. The attempt costs time, but in a worker thread, so other requests are
  served.
- **F3. The encode raises.** One warning from the adapter. The run completes
  with no embedding merges.
- **F4. The port returns a malformed result** (wrong length, not a
  sequence). Unchanged: the booster ignores it (`:1271-1276`). Not logged by
  this slice; the host adapter cannot produce it.
- **F5. The request is cancelled while the build is in its thread.** The
  coroutine stops waiting; the thread runs to its end and its result is
  dropped. No draft is saved, because the save happens after the await.

### Concurrency

- Any number of FAQ runs may be in flight. Each with a port has its own
  worker thread for its build.
- Loads: the service's load lock already gives one load per service however
  many threads ask (shared-service contract). Runs that arrive during a load
  wait for it and then use the loaded model.
- Encodes: one at a time on this model (I4). The third-party model object is
  not documented as safe for concurrent `encode` calls from several threads.
- The worker threads come from the event loop's default executor, which the
  intent router also uses. A long FAQ build holds one of its threads.
- State table for an embed call arriving at the service:

  | Service state | What the embed call does |
  |---|---|
  | Not loaded, no load in flight | Loads, then encodes |
  | Load in flight (another run) | Waits for it, then encodes or fails with it |
  | Loaded, idle | Encodes |
  | Loaded, another embed call running | Waits its turn, then encodes |
  | Last load failed | Loads again (L6) |

### Execution model (R8, AGENTS.md 3k.4)

In-process threads only. Nothing is written to disk or shared between
processes by this slice.

Components, all standard library:

- **`asyncio.to_thread`** for the build. Guarantee used: the callable runs
  in the loop's default executor and the coroutine resumes with its return
  value or exception. Closes L1 and L3.
- **A `threading.Lock` held for the whole of the adapter's embed call.**
  Guarantee used: mutual exclusion. Closes I4. It sits in the host adapter
  module and is shared by every adapter object, because adapters are created
  per build and the FAQ identity has one service.
- **The service's existing load lock.** Unchanged; closes "one load".

Explicit assumptions, not covered by the components:

- The FAQ identity's service is used only through the FAQ adapter. If
  another holder later asks the provider for the same four values, its
  encodes would not take the adapter's lock.
- A thread cannot be cancelled; F5 states what follows.
- The build reads its inputs and returns a new result. It shares no mutable
  state with the event loop thread. The implementation must confirm this for
  the recorder callback and state it in its plan.

### Review Contract

- Acceptance criteria:
  - C1 (L1). Test through the real service, adapter, provider and service
    class, with only the third-party `sentence_transformers` package
    replaced: during `generate` with a port, the stand-in records the thread
    that constructed the model and the thread that encoded. Neither is the
    event loop's thread.
  - C2 (L1). Same setup, with the stand-in holding the construction open:
    another coroutine on the same loop runs to completion while `generate`
    is still waiting.
  - C3 (L2). `generate` with no port: the build runs on the event loop's
    thread. The existing FAQ service tests pass unedited.
  - C4 (L3, L4). For one input, `generate` with a port returns the same
    result as `build_ticket_faq_markdown` called directly with that port,
    both when the model was already loaded and when it was not.
  - C5 (L5, F1, I2). With the stand-in failing every construction:
    `generate` returns the result it returns with no port, and the adapter
    logged one warning naming the FAQ model and the error.
  - C6 (L5, F3). With the stand-in loading and then raising on encode: as
    C5.
  - C7 (L6). After a failed load, the stand-in is made to work; the next
    `generate` merges the rows the stand-in places close together. The
    package saw two constructions.
  - C8 (I4). Several runs at once, with the stand-in counting encodes in
    flight: the count never exceeds one, and every run returns its result.
  - C9 (F5). A run is cancelled while the stand-in holds the encode open,
    then the encode is released: no draft was saved, and a later run works.
  - C10 (I5, I6). `tests/test_embedding_shared_service.py`,
    `tests/test_embedding_model_revision.py` and
    `tests/test_embedding_faq_port_provider.py` pass unedited.
- Reachability proof, to be shown by the implementation: the one caller that
  passes a port is the service built in
  `atlas_brain/_content_ops_services.py:285-296`, reached from
  `atlas_brain/api/__init__.py:267-270` behind the booster flag.
- Affected surfaces: the FAQ service's `generate` (one await added on the
  port path) and the host adapter's `embed_texts` (a lock and a warning).
- Risk areas: none while the flag is off; the deployed process takes L2.
- Not covered: the real FAQ model. It is not in this machine's cache.
- Reviewer rules triggered: R2, R8.

### Restriction review

- restriction: one encode at a time on the FAQ model | the third-party model
  gives no guarantee for concurrent encodes, and FAQ runs are rare and
  already CPU-bound | kept.
- restriction: no wait between load attempts is NOT added | runs are started
  by a person or a job, not per message; a wait would make a run after the
  files arrive still skip the booster, for no saving | not introduced.
- restriction: no timeout on the build is NOT added | no caller needs one
  today; a timeout would turn a slow run into a failed report | not
  introduced.
- restriction: a run waits for the model instead of skipping it | a report
  that differs by whether a model happened to be loaded cannot be reproduced
  | kept.

### Mechanism

mechanism: the blocking build is moved to a worker thread at the one
coroutine that calls it, and embed calls are serialized by a lock at the
adapter | strongest available at this owner: the same. Making the port
itself asynchronous would be stronger, but the build is a synchronous
function with five synchronous script callers and that is a rewrite, not
this slice | justified.

### Closure declarations

- **Coroutines that run the FAQ build: CLOSED, ENUMERATED.**
  `TicketFAQMarkdownService.generate`. The deflection report service calls
  it and adds no call of its own.
- **Callers that pass a port: CLOSED, ENUMERATED.** The service built by
  `_build_ticket_faq_service` when the flag is on.
- **Ways an embed call can fail: OPEN.** Any exception from the load or the
  encode. L5 logs all of them at the adapter without listing kinds.

### Boundary-change enumeration

None. No validation rule, limit or admission check is added or changed.

### Deployed-config probing

To be repeated by the implementation. Read on 2026-12-30, names only:
neither environment file of the `atlas-api` user unit, nor the unit's own
environment, sets `ATLAS_CONTENT_OPS_FAQ_EMBEDDING_BOOSTER_ENABLED`. The
deployed process resolves no port and takes L2.

### Files touched

- `plans/PR-Embedding-FAQ-Load-Off-Loop-Contract.md`

## Mechanism

A document. See the sections above for the mechanism the implementation must
use.

## Intentional

- **The whole build moves to the thread, not only the embed call.** The
  embed call sits several synchronous calls deep; moving only it would mean
  making that chain asynchronous.
- **Only the port path moves.** The deployed path with the flag off is not
  touched by a slice whose purpose is the model. See Deferred.
- **The warning is a log line, not an entry in the FAQ result.** The
  result's warnings are part of what a buyer's report is built from; adding
  to them is a product decision. See the open decision below.
- **The lock is at the adapter, not in the service class.** A lock in the
  service class would also serialize the router's query embeddings, which is
  a change to a hot path this slice does not own.

### Open decision for the operator

When the booster fails, should the FAQ result itself say so (a new entry in
its `warnings`, saved with the draft), in addition to the log line? This
contract says no: log only. Say so at review if the result should carry it;
the contract will be amended before any code.

## Deferred

- **The FAQ build with no port also runs on the event loop.** It is
  CPU-bound and deterministic, with no model. Moving it changes the deployed
  path and needs its own slice.
- **Concurrent encodes on the default model** by the intent router through
  the executor. Same third-party object, no lock today.
- Making the repetition threshold or model a setting.
- Acting on the repetition flag in replies or retrieval.
- `graphiti-wrapper` model revision.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- Every line reference above was read from `main` at `a48a5e050`.
- The plan gates pass for this file.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Embedding-FAQ-Load-Off-Loop-Contract.md` | 314 |
| **Total** | **314** |
