# PR-Embedding-FAQ-Load-Off-Loop

## Why this slice exists

Implements `plans/PR-Embedding-FAQ-Load-Off-Loop-Contract.md` (L1 to L6),
accepted by the operator on 2026-12-31 and merged in #2609. A FAQ run with
an embedding port loaded and ran the model inside `async def generate`, on
the event loop, so one first load or one long encode stopped every other
request in the process. When the model could not load, the booster dropped
the error and nothing was logged by the FAQ path.

Diff-budget override: the code change is 36 added lines in two files; the tests are 378 lines because each contract criterion is its own test against the real service, adapter, provider and FAQ builder, and the plan is the rest.

### Problem-derived contract

- Root cause: `TicketFAQMarkdownService.generate` called the synchronous
  builder directly, and the builder's booster calls the embedding port. The
  blocking call sat one frame under a coroutine. Separately, the booster
  catches every exception from the port by design, and the adapter added no
  line of its own.
- Correct fix must touch/change: the one call site in `generate` (run the
  build in a worker thread when a port is present, and await it) and the
  host adapter (log a failed embed call before re-raising; let one embed
  call at a time reach the FAQ model).
- Must not change: the builder's signature and synchronous nature (I6), the
  no-port path (L2), the result of a run (L4), the provider, the service
  class, the router and the detector (I5), and the booster's rule that a
  failed embed leaves the FAQ as if there were no port.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 4

1. `extracted_content_pipeline/ticket_faq_markdown.py` -- `generate` binds
   the build's arguments once and runs it with `asyncio.to_thread` when an
   embedding port is resolved; with no port it calls it on the calling
   thread as before. The draft save stays after it, on the loop.
2. `atlas_brain/_content_ops_infrastructure.py` -- a module-level
   `threading.Lock` shared by every FAQ adapter is held around the host
   embed call; a failed call logs one warning naming the model and the
   error, then re-raises.
3. `tests/test_embedding_faq_load_off_loop.py` (new) -- C1 to C9.

### Execution model (R8, AGENTS.md 3k.4)

In-process threads only; nothing durable, nothing across processes.

- **`asyncio.to_thread`** (standard library, the loop's default executor)
  carries the whole build. The coroutine awaits it, so the run returns only
  when the build has finished (L3). Closes L1 for every caller of
  `generate`, since `generate` is the only place the service calls the
  builder.
- **`_FAQ_EMBED_LOCK`** (a `threading.Lock`), held for the whole of one
  `embed_batch` call, including a first load. At most one thread is inside
  the FAQ model for every interleaving of runs (I4). It is module-level
  because the builder returns a new adapter per call over one shared
  service.
- **The provider's `_services_lock` and the service's `_load_lock`** are
  unchanged and still give one construction per successful load.

Shared state between the worker thread and the loop: none that is mutable.
The build receives the normalized opportunities, which `generate` does not
touch again, plain configuration values, and the port. `generate` passes no
`embedding_merge_recorder`, so no callback runs on the worker thread.

Failure and cancellation: a failed load or encode raises out of the adapter
into the booster, which skips the merge; the next run asks the service
again, with no wait (L6). A thread cannot be cancelled: when the awaiting
task is cancelled the thread finishes, its result is dropped, and the save
that follows the await does not run (F5).

Assumption outside the components: the default executor has a free thread.
Runs that wait on the lock each hold one executor thread while they wait.

### Review Contract

- Acceptance criteria (ids are the contract's):
  - C1. `test_the_model_is_constructed_and_run_off_the_event_loop`.
  - C2. `test_another_coroutine_finishes_while_the_model_is_still_loading`.
  - C3. `test_a_run_with_no_port_builds_on_the_calling_thread`; the existing
    FAQ service tests are not edited and pass.
  - C4. `test_the_run_returns_the_builds_result_cold_and_warm`.
  - C5. `test_a_failed_load_is_logged_and_the_run_equals_a_run_with_no_port`.
  - C6. `test_a_failed_encode_is_logged_and_the_run_equals_a_run_with_no_port`,
    `test_a_working_model_logs_no_warning`.
  - C7. `test_the_run_after_a_failed_load_loads_again_and_merges`.
  - C8. `test_runs_at_once_encode_one_at_a_time`.
  - C9. `test_a_run_cancelled_during_the_encode_saves_no_draft`.
  - C10. `tests/test_embedding_shared_service.py`,
    `tests/test_embedding_model_revision.py` and
    `tests/test_embedding_faq_port_provider.py` are not edited and pass.
- Reachability proof: `atlas_brain/api/__init__.py:267-270` builds the port
  only when the booster flag is on; `_content_ops_services.py:282-296`
  passes it into the FAQ service's config, and `generate` resolves it from
  there. No other application code gives the service a port.
- Affected surfaces: none in signatures. A run with a port now uses one
  default-executor thread for the length of the build.
- Risk areas: the default executor is shared with other `to_thread` users;
  FAQ runs queued on the lock hold a thread each. With the flag off the
  deployed process never takes the new branch.
- Not covered: the real mxbai model. It is not in this machine's cache; the
  stand-in sits at the third-party boundary.
- Reviewer rules triggered: R1, R2, R8, R10.

### Closure declarations

- **Callers of the builder inside the service: CLOSED, ENUMERATED.** One,
  in `generate`.
- **Paths by which the FAQ model is run: CLOSED, ENUMERATED.** One,
  `_HostEmbeddingPort.embed_texts`; the lock and the warning are there.
- **Other callers of `build_ticket_faq_markdown`: OPEN, DERIVED.** Scripts
  and tests call it directly and are unchanged; they are synchronous
  callers and choose their own thread.

### Boundary-change enumeration

None. No guard, validator or admission rule is added or moved.

### Deployed-config probing

Read on 2026-12-31, names only: neither environment file of the `atlas-api`
user unit, nor the unit's own environment, sets
`ATLAS_CONTENT_OPS_FAQ_EMBEDDING_BOOSTER_ENABLED`. The flag defaults to
false, so the deployed process builds no port and takes the unchanged
calling-thread branch.

### Files touched

- `atlas_brain/_content_ops_infrastructure.py`
- `extracted_content_pipeline/ticket_faq_markdown.py`
- `plans/PR-Embedding-FAQ-Load-Off-Loop.md`
- `tests/test_embedding_faq_load_off_loop.py`

## Mechanism

`generate` builds a `functools.partial` over `build_ticket_faq_markdown`
with the same arguments it passed before, then awaits
`asyncio.to_thread` on it if a port was resolved and calls it directly
otherwise. Everything after it, including the draft save, is unchanged and
runs on the loop.

`_HostEmbeddingPort.embed_texts` takes `_FAQ_EMBED_LOCK`, calls the host
service's `embed_batch`, and on any exception logs
`FAQ embedding failed (model=...): ...` at warning level and re-raises.

mechanism: the blocking call is moved to a worker thread at its only call
site, and a lock at the only path to the model | strongest available at
this owner: the same; the builder stays synchronous by contract (I6), so
the caller is where the thread is chosen | justified.

restriction: one embed call at a time on the FAQ model | the third-party
model object is shared by every run and is not documented as safe for
concurrent encodes; runs are rare and each is one batch | kept.

## Intentional

- **The whole build goes to the thread, not only the embed call.** The
  builder is synchronous and calls the port from inside; moving only the
  embed would mean making the builder asynchronous, which I6 rules out.
- **No port, no thread.** The deployed path stays exactly as it is (L2);
  moving it is its own slice.
- **The warning is in the adapter, not the booster.** The booster is in the
  extracted package and swallows by design; the adapter is the host's code
  and knows the model's name. The provider's own error line for a failed
  load is unchanged, so a failed load shows both.
- **A log line only.** The FAQ result's `warnings` are not changed, as the
  contract was accepted.
- **No back-off after a failed load.** L6: the next run tries again.
- **The lock is held across a first load.** The service's own load lock
  would make the others wait anyway.
- **The tests carry their own stand-in package and an in-memory draft
  table.** The database and the third-party package are the two outside
  boundaries; everything between them is real.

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

- The new file with the three unedited embedding test files,
  `tests/test_atlas_content_ops_infrastructure.py` and the FAQ test files,
  in the ordinary run with the database port pointed away from the live
  database and no GPU visible.
- Three mutations, each restored afterwards: the build always on the
  calling thread; no lock; the warning lowered to debug. Each fails at
  least one new test.
- `tests/test_faq_deflection_paid_postgres_smoke.py` has three failing
  tests on `main` without this change (`ValueError: too many values to
  unpack`); they are not from this diff and are not fixed here.

## Estimated diff size

| File | LOC |
|---|---:|
| `atlas_brain/_content_ops_infrastructure.py` | 24 |
| `extracted_content_pipeline/ticket_faq_markdown.py` | 14 |
| `plans/PR-Embedding-FAQ-Load-Off-Loop.md` | 212 |
| `tests/test_embedding_faq_load_off_loop.py` | 378 |
| **Total** | **628** |
