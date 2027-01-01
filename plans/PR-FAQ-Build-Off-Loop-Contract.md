# PR-FAQ-Build-Off-Loop-Contract

## Why this slice exists

Deferred from #2609 and #2610. A FAQ run with no embedding port does all of
its work on the event loop. That is the path the deployed process takes, and
while it runs nothing else in the process is served.

This document is the contract only. It changes no code. Implementation starts
after the operator accepts it.

### Problem-derived contract

Read from the code on `main` at `98325d7e8`:

- `TicketFAQMarkdownService.generate` is a coroutine
  (`extracted_content_pipeline/ticket_faq_markdown.py:579`).
- It turns the source rows into opportunities by calling
  `source_rows_to_campaign_opportunities(...)` directly (`:627`). This runs
  on the event loop on every run, with or without a port.
- It then builds the FAQ. With a port the build runs in a worker thread
  (`:685`, added by #2610). With no port it runs on the calling thread
  (`:687`), which is the event loop.
- Both steps are plain Python over every row: no model, no network, no
  database. They block for as long as they take.
- `FAQDeflectionReportService.generate` awaits the FAQ run and then calls
  `build_deflection_report_artifact(...)` directly
  (`extracted_content_pipeline/faq_deflection_report.py:1706`, `:1723`), also
  on the event loop.
- The API accepts up to 1000 rows inline and 10000 rows from a file
  (`extracted_content_pipeline/api/control_surfaces.py:165-166`).
- The deployed process has no port (the booster flag is unset), so every
  deployed FAQ run and deflection report takes the on-loop path.

Measured on this machine on 2026-12-31, CPU only, with generated ticket rows
(about 45 words each, twelve topics). The event-loop stall is the longest gap
seen by a coroutine that sleeps 5 ms in a loop while `generate` runs:

| Rows | Normalize | Build | Report artifact | Event-loop stall |
|---:|---:|---:|---:|---:|
| 200 | 0.032 s | 0.270 s | 0.004 s | 0.305 s |
| 2000 | 0.333 s | 2.651 s | 0.011 s | 2.825 s |
| 10000 | 2.176 s | 10.453 s | 0.046 s | 11.719 s |
| 35000 | 5.267 s | 34.992 s | 0.154 s | 40.273 s |

The same normalize and build, run through `asyncio.to_thread`: 1000 rows
took 1.202 s with a longest stall of 0.010 s, and 10000 rows took 11.889 s
with a longest stall of 0.012 s.

Real tickets will give different times. The shape is what matters: the stall
equals the whole run and grows with the row count, and a worker thread
removes it.

Root cause: the normalize, build and report steps are blocking functions
called from coroutines, and only one of the three calls, on one of its two
branches, was moved off the loop.

Correct fix must touch/change: the two coroutines that call these functions,
`TicketFAQMarkdownService.generate` and
`FAQDeflectionReportService.generate`.

Must not change: what a run returns for a given input; the three synchronous
functions and their signatures; the seven scripts that call
`build_ticket_faq_markdown` outside any event loop; the port path's model
behavior from #2610 (one embed call at a time, the warning on failure); the
row limits; when and where the draft is saved.

## Scope (this PR)

Ownership lane: content-ops/faq
Slice phase: Production hardening
Max files: 1

This PR adds this document only.

### Terms

- **FAQ run**: one call of `TicketFAQMarkdownService.generate`, directly or
  through the deflection report service.
- **Report run**: one call of `FAQDeflectionReportService.generate`. It
  contains one FAQ run.
- **Blocking step**: normalizing the rows, building the FAQ, or building the
  report artifact.

### Behavior

- **N1. No blocking step of a FAQ run executes on the event loop.** Normalize
  and build run in a worker thread, with or without a port. The coroutine
  awaits them.
- **N2. No blocking step of a report run executes on the event loop.** The
  report artifact is built in a worker thread after the FAQ run returns.
- **N3. The result is what the run returns today.** Same markdown, items,
  checks, warnings and saved ids for the same input.
- **N4. A run still waits for its own work.** It returns when the build has
  finished. There is no partial or queued result.
- **N5. Argument errors are raised as today.** The `max_text_chars` check
  (`:626`) stays on the calling side and raises before any thread starts.
  An exception from a blocking step reaches the caller unchanged, with the
  same type and message.

This replaces L2 of the earlier contract
(`plans/PR-Embedding-FAQ-Load-Off-Loop-Contract.md`: "a FAQ run with no port
builds on the calling thread"). L1 and L3 to L6 of that contract stay.

### Invariants

- **I1.** The draft is saved after the build returns, on the event loop, as
  today. No worker thread touches a database connection.
- **I2.** `source_rows_to_campaign_opportunities`,
  `build_ticket_faq_markdown` and `build_deflection_report_artifact` stay
  synchronous functions with the same signatures. Scripts and other
  synchronous callers are unaffected.
- **I3.** The row limits are not changed and no new limit is added.
- **I4.** A worker thread reads the run's inputs and returns a new result.
  It shares no mutable state with the event loop thread or with another
  run's thread.
- **I5.** The host adapter, the provider and the embedding service class are
  not edited.

### Failure cases

- **F1. A blocking step raises.** The exception reaches the caller of
  `generate` as it does today. If the step is normalize or build, no draft
  is saved. If it is the report artifact, the FAQ run before it has already
  returned and saved its draft, as it does today: the report service awaits
  the FAQ run, save included, before it builds the artifact. This slice does
  not move the save (I1), so that draft stays.
- **F2. The request is cancelled while a step is in its thread.** The
  coroutine stops waiting; the thread runs to its end and its result is
  dropped. A thread cannot be stopped, so the CPU time is spent either
  way. Cancelled during normalize or build, no draft is saved, because the
  save comes after that await. Cancelled during the report artifact, the
  draft the FAQ run saved before it stays, as in F1.
- **F3. The default executor has no free thread.** The run waits for one.
  It does not fall back to the event loop.

### Concurrency

- Any number of runs may be in flight. Each has one worker thread at a time:
  one for normalize and build, and a report run then one for the artifact.
- The steps are pure Python, so concurrent runs share one core between them
  and each takes longer. The event loop is not held: it gets the interpreter
  back within the switch interval, which the measurement above shows as a
  stall of about 0.01 s.
- The worker threads come from the event loop's default executor, which LLM
  calls and the intent router also use. A 10000-row run holds one of its
  threads for the length of the run.
- With a port, embed calls stay one at a time under the adapter's lock
  (#2610). Nothing in this slice changes that.

State table for a run:

| Run state | Event loop | Worker thread |
|---|---|---|
| Arguments being resolved | Runs, short | None |
| Normalize and build | Free | One, busy |
| Saving the draft | Awaits the database | None |
| Report artifact (report run only) | Free | One, busy |
| Cancelled during normalize and build | Free, run ended, no draft | Finishes, result dropped |
| Cancelled during the report artifact | Free, run ended, draft already saved | Finishes, result dropped |

### Execution model (R8, AGENTS.md 3k.4)

In-process threads only. Nothing is written to disk or shared between
processes by this slice.

Component, standard library:

- **`asyncio.to_thread`** for each blocking step. Guarantees used: the
  callable runs in the loop's default executor; the coroutine resumes with
  its return value or its exception; the caller's context variables are
  copied into the thread. Closes N1, N2, N4 and N5.

Explicit assumptions, not covered by the component:

- The three functions keep no module-level mutable state. Read on `main` at
  `98325d7e8`: none of the three modules has a module-level list, dict or
  set that is assigned empty, a `global` statement, or a cache decorator.
  The implementation must confirm this by reading the call chains and state
  it in its plan.
- The rows passed in are not changed by the caller while the run is in
  flight. The API builds them per request.
- A thread cannot be cancelled; F2 states what follows.

### Review Contract

- Acceptance criteria:
  - C1 (N1). `generate` with no port, with the build held open by a test
    hook at the repository boundary or by a large input: the thread that ran
    the build is not the event loop's thread.
  - C2 (N1). Same for normalize: the thread that ran
    `source_rows_to_campaign_opportunities` is not the event loop's thread,
    with and without a port.
  - C3 (N1). While a no-port `generate` is in its build, another coroutine
    on the same loop runs to completion.
  - C4 (N2). In a report run, the thread that built the report artifact is
    not the event loop's thread.
  - C5 (N3). For one input, `generate` returns a result equal to calling the
    synchronous functions directly in order, with no port and with a port.
    The report run's markdown and summary equal
    `build_deflection_report_artifact` called directly on that result.
  - C6 (N5, F1). `max_text_chars=0` raises the same `ValueError` and no
    worker thread was started. A build that raises reaches the caller with
    the same exception and no draft is saved. A report artifact that raises
    reaches the caller with the same exception, and the draft the FAQ run
    saved before it is still there.
  - C7 (F2). A no-port run is cancelled mid-build: no draft was saved, and a
    later run on the same service works.
  - C8 (I1). The draft save runs on the event loop's thread.
  - C9 (concurrency). Several no-port runs at once each return the result a
    single run returns for its input.
  - C10 (I2, I5). `tests/test_extracted_ticket_faq_markdown.py`,
    `tests/test_embedding_shared_service.py`,
    `tests/test_embedding_model_revision.py` and
    `tests/test_embedding_faq_port_provider.py` pass unedited.
    `tests/test_embedding_faq_load_off_loop.py` passes with one edit: its
    test of the old L2 ("a run with no port builds on the calling thread")
    is replaced by C1.
- How the tests observe a thread: real service, real functions, real
  in-memory draft repository as in #2610. The thread is recorded by a
  wrapper the test places around the function under its own module name; the
  test asserts on the recorded thread and on the result, not on call
  arguments.
- Reachability proof, to be shown by the implementation: the routes that
  reach the two `generate` coroutines through the services built in
  `atlas_brain/_content_ops_services.py`.
- Affected surfaces: every FAQ run and every deflection report run in the
  deployed process. Timing changes; output does not.
- Risk areas: the deployed path. A run now occupies a default-executor
  thread instead of the loop.
- Not covered: real customer tickets at the file limit.
- Reviewer rules triggered: R2, R8.

### Restriction review

- restriction: a cap on concurrent FAQ builds is NOT added | runs are
  started by one operator or a buyer's submit, a handful at most; a cap
  would make a run wait for another tenant's run for no measured saving |
  not introduced.
- restriction: a timeout on the build is NOT added | no caller needs one; it
  would turn a large paid report into a failed one | not introduced.
- restriction: the row limits are NOT lowered | with the build off the loop
  the limits no longer decide how long other requests wait | not changed.

### Mechanism

mechanism: each blocking step is moved to a worker thread at the coroutine
that calls it | strongest available at this owner: a process pool would also
free the core, not only the loop, but it needs every argument and result to
cross a process boundary, and the port and its model cannot | justified.

### Closure declarations

- **Blocking steps inside the two `generate` coroutines: CLOSED,
  ENUMERATED.** Normalize (`ticket_faq_markdown.py:627`), build (`:685`,
  `:687`), report artifact (`faq_deflection_report.py:1723`). Argument
  resolution before them is constant-time per argument.
- **Other coroutines that call `source_rows_to_campaign_opportunities`:
  OPEN.** `atlas_brain/_content_ops_input_provider.py:845` and `:963`,
  `extracted_content_pipeline/ingestion_diagnostics.py:104` and `:228`,
  `extracted_content_pipeline/sales_brief_generation.py:132`. Not in this
  slice. See Deferred.

### Boundary-change enumeration

None. No validation rule, limit or admission check is added or changed.

### Deployed-config probing

None needed. The change applies to every run whatever the configuration.
The implementation repeats the flag probe from #2610 only to state which
branch the deployed process takes.

### Files touched

- `plans/PR-FAQ-Build-Off-Loop-Contract.md`

## Mechanism

A document. See the sections above for the mechanism the implementation must
use.

## Intentional

- **Normalize moves with the build, in one thread hop.** It is about a sixth
  of the measured stall and sits on the same path; leaving it would leave a
  2 s stall at the file limit.
- **The port branch and the no-port branch become one.** Every run takes the
  worker thread. Two branches existed only because #2610 was scoped to the
  model.
- **The report artifact moves too, though it is small.** The report is not
  capped by item count, so its cost follows the data, and one more await is
  cheaper than a second slice.
- **Threads, not processes.** See Mechanism.
- **No cap, no timeout.** See Restriction review.

## Deferred

- **Other coroutines that normalize rows on the event loop**: the Content
  Ops input provider, ingestion diagnostics and sales brief generation
  (listed under Closure declarations). Each is its own path with its own
  limits.
- **CPU cost of the build itself.** About 1 ms per row here. This slice
  moves the work; it does not make it cheaper.
- Concurrent encodes on the default model by the intent router.
- Making the repetition threshold or model a setting; acting on the
  repetition flag.
- `graphiti-wrapper` model revision.
- Whether production loads should refuse the network.
- Three failing tests in `tests/test_faq_deflection_paid_postgres_smoke.py`
  on `main`.

Parked hardening: none.

## Verification

- Every line reference above was read from `main` at `98325d7e8`.
- The timings above were produced by two scratch scripts on 2026-12-31 and
  are not part of the repository.
- The plan gates pass for this file.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-FAQ-Build-Off-Loop-Contract.md` | 327 |
| **Total** | **327** |
