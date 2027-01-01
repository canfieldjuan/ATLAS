# PR-FAQ-Build-Off-Loop

## Why this slice exists

Implements `plans/PR-FAQ-Build-Off-Loop-Contract.md` (N1 to N5), accepted by
the operator on 2026-12-31. A FAQ run with no embedding port, which is the
deployed path, normalized its rows and built the FAQ inside
`async def generate`, on the event loop. A deflection report run then
rendered its artifact on the loop as well. The contract's timing table shows
the loop stopped for about 12 seconds at the file row cap; every other
request in the process waited.

Diff-budget override: the code change is 34 added lines in two files; the new test file is 370 lines because each contract criterion is its own test against the real services and the real normalize, build and report functions, and the plan is the rest.

### Problem-derived contract

- Root cause: `TicketFAQMarkdownService.generate` called the synchronous
  row normalizer directly for every run and the synchronous builder directly
  when no port was resolved. `FAQDeflectionReportService.generate` called
  the synchronous report builder directly. Each blocking call sat one frame
  under a coroutine.
- Correct fix must touch/change: the two call sites in the FAQ service's
  `generate` (normalize and build together in one worker thread, for every
  run) and the one call site in the report service's `generate`.
- Must not change: the three synchronous functions and their signatures
  (I2), the result of a run (N3), where the `max_text_chars` check raises
  (N5), the draft save on the loop after the build (I1), any limit (I3),
  the host adapter, the provider and the embedding service (I5).

## Scope (this PR)

Ownership lane: content-ops/faq
Slice phase: Production hardening
Max files: 5

1. `extracted_content_pipeline/ticket_faq_markdown.py` -- `generate` runs
   normalize and build in one local function through `asyncio.to_thread`
   for every run. The port and no-port branches become one. The
   `max_text_chars` check stays before it, on the calling side.
2. `extracted_content_pipeline/faq_deflection_report.py` -- `generate`
   awaits `asyncio.to_thread` on the report builder.
3. `tests/test_faq_build_off_loop.py` (new) -- C1 to C9.
4. `tests/test_embedding_faq_load_off_loop.py` -- the test for the replaced
   rule L2 (no port, no thread) becomes a test that a no-port run also uses
   one worker thread. No other test in the file changes.

### Execution model (R8, AGENTS.md 3k.4)

In-process threads only; nothing durable, nothing across processes.

- **`asyncio.to_thread`** (standard library, the loop's default executor)
  carries normalize and build as one call, and the report render as a
  second call. Each coroutine awaits its call, so a run returns only when
  the work has finished (N4). `to_thread` copies the caller's context
  variables into the thread.
- **No new lock.** The FAQ embed lock in the host adapter is unchanged and
  still lets one embed call at a time reach the model.

Shared state between a worker thread and the loop: none that is mutable.
The thread reads the caller's source rows and plain resolved values and
returns two new objects. `generate` does not touch the rows while the
thread runs. The three modules hold no module-level mutable container, no
`global` statement and no cache decorator in these call chains, so
concurrent runs share nothing (I4).

Failure and cancellation: an exception in the thread is re-raised by the
await, unchanged. A thread cannot be cancelled: when the awaiting task is
cancelled the thread finishes and its result is dropped. In normalize and
build, either one means the draft save after the await does not run. In the
report render, the FAQ run has already returned and saved its draft, as
before this change, and that draft stays (F1, F2).

Assumption outside the components: the default executor has a free thread.
Every FAQ run now holds one for the length of its build.

### Review Contract

- Acceptance criteria (ids are the contract's):
  - C1. `test_a_run_with_no_port_normalizes_and_builds_off_the_event_loop`.
  - C2. `test_a_run_with_a_port_normalizes_and_builds_off_the_event_loop`.
  - C3. `test_another_coroutine_finishes_while_a_no_port_build_is_running`.
  - C4. `test_a_report_run_builds_its_artifact_off_the_event_loop`.
  - C5. `test_the_run_equals_the_synchronous_functions_called_in_order`,
    `test_the_report_run_equals_the_report_built_directly`.
  - C6. `test_a_bad_argument_raises_before_any_worker_thread_starts`,
    `test_a_step_that_raises_reaches_the_caller_and_saves_no_draft`,
    `test_a_report_step_that_raises_reaches_the_caller_and_the_draft_stays`.
  - C7. `test_a_run_cancelled_mid_build_saves_nothing_and_the_next_run_works`,
    `test_a_report_run_cancelled_in_its_artifact_step_keeps_the_saved_draft`.
  - C8. `test_the_draft_is_saved_on_the_event_loop_after_the_build`.
  - C9. `test_concurrent_no_port_runs_each_return_their_own_result`.
  - C10. `tests/test_extracted_ticket_faq_markdown.py`,
    `tests/test_embedding_shared_service.py`,
    `tests/test_embedding_model_revision.py` and
    `tests/test_embedding_faq_port_provider.py` are not edited and pass;
    `tests/test_embedding_faq_load_off_loop.py` passes with the one edit
    named in Scope.
- Reachability proof: `atlas_brain/_content_ops_services.py:142-143` and
  `:291`, `:421`, `:482` build the two services the Content Ops routes use.
  Both `generate` methods are the only places those services call the three
  functions.
- Affected surfaces: none in signatures or results. Every FAQ run now uses
  one default-executor thread for its build, and a report run a second one
  for a short render.
- Risk areas: the default executor is shared with other `to_thread` users.
  The build is CPU-bound Python, so it still competes for the interpreter
  lock; the loop gets its turns but the process does no more work per
  second than before.
- Not covered: a real Postgres draft table (the in-memory table stands at
  that boundary) and the real embedding model.
- Reviewer rules triggered: R1, R2, R8, R10.

### Closure declarations

- **Blocking calls under the two `generate` coroutines: CLOSED,
  ENUMERATED.** Three: normalize, build, report render. All three now run
  in a worker thread.
- **Synchronous callers of the three functions: OPEN, DERIVED.** Nine
  scripts call one or more of them directly and are unchanged; they choose
  their own thread.
- **Other coroutines that call the row normalizer on the loop: OPEN,
  ENUMERATED, deferred.** `atlas_brain/_content_ops_input_provider.py`,
  `extracted_content_pipeline/ingestion_diagnostics.py` and
  `extracted_content_pipeline/sales_brief_generation.py`.

### Boundary-change enumeration

None. No guard, validator or admission rule is added, moved or loosened.
The `max_text_chars` check is the same line in the same place.

### Deployed-config probing

No setting gates this change. The deployed process builds the FAQ service
with no port (the booster flag is unset, as read by name on 2026-12-31 for
the load-off-loop slice), so it takes the changed path on every FAQ run
once this code is running.

### Files touched

- `extracted_content_pipeline/faq_deflection_report.py`
- `extracted_content_pipeline/ticket_faq_markdown.py`
- `plans/PR-FAQ-Build-Off-Loop.md`
- `tests/test_embedding_faq_load_off_loop.py`
- `tests/test_faq_build_off_loop.py`

## Mechanism

In the FAQ service, `generate` resolves its arguments and raises on a bad
`max_text_chars` as before. It then defines one local synchronous function
that calls the row normalizer and the builder in order, with the same
arguments as before, and returns both results. `generate` awaits
`asyncio.to_thread` on that function. The warnings merge and the draft save
that follow are unchanged and run on the loop. The `functools.partial`
import is no longer used and is removed.

In the report service, `generate` awaits `asyncio.to_thread` on the report
builder with the same arguments.

mechanism: each blocking call is moved to a worker thread at its only call
site in the service | strongest available at this owner: the same; the
functions stay synchronous by contract (I2), so the caller is where the
thread is chosen | justified.

restriction: none added. No cap, timeout or limit on runs or threads.

## Intentional

- **One thread hop for normalize and build.** They run back to back on the
  same data; two hops would add a loop round trip and nothing else.
- **The report render gets its own hop.** It is in a different service and
  runs after the FAQ run has returned, including its draft save.
- **Threads, not processes.** The rows and results would have to be pickled
  both ways, and the embedding port cannot cross a process boundary.
- **The argument check stays on the calling side.** A bad argument raises
  with no thread started (N5).
- **The tests wrap the three functions with a pass-through** that records
  the thread and can hold or fail the step. They assert on the thread and
  the result, never on the arguments.

## Deferred

- **Other coroutines that normalize rows on the loop**: the input provider,
  ingestion diagnostics and sales brief generation.
- **The CPU cost of the build itself.** This slice frees the loop; it does
  not make the build faster.
- **Concurrent encodes on the default model** by the intent router.
- Making the repetition threshold or model a setting.
- Acting on the repetition flag in replies or retrieval.
- `graphiti-wrapper` model revision.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- The new file with `tests/test_embedding_faq_load_off_loop.py`, the FAQ
  service tests and the three unedited embedding test files, in the
  ordinary run with the database port pointed away from the live database
  and no GPU visible.
- Three mutations, each restored afterwards: normalize and build called on
  the loop; the report built on the loop; the `max_text_chars` check moved
  inside the thread. Each fails at least one new test.
- `tests/test_faq_deflection_paid_postgres_smoke.py` has three failing
  tests on `main` without this change (`ValueError: too many values to
  unpack`); they are not from this diff and are not fixed here.

## Estimated diff size

| File | LOC |
|---|---:|
| `extracted_content_pipeline/faq_deflection_report.py` | 6 |
| `extracted_content_pipeline/ticket_faq_markdown.py` | 60 |
| `plans/PR-FAQ-Build-Off-Loop.md` | 216 |
| `tests/test_embedding_faq_load_off_loop.py` | 11 |
| `tests/test_faq_build_off_loop.py` | 370 |
| **Total** | **663** |
