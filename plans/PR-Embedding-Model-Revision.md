# PR-Embedding-Model-Revision

## Why this slice exists

Implements the accepted contract `plans/PR-Embedding-Model-Revision-Contract.md`
(R1 to R5, criteria C1 to C7). Atlas loaded the sentence-transformers model
`all-MiniLM-L6-v2` by name only, so its weights were whatever the model hub
served on the day of a machine's first download, while the intent router and
repetition detection compare scores against fixed thresholds.

Diff-budget override: the product change is 57 added lines across three files; the test file that proves the contract's seven criteria is 297 and the plan doc is the rest. The change cannot ship without its tests and the plan is required for a non-Markdown diff, so there is no smaller reviewable piece.

### Problem-derived contract

- Root cause: the default model's identity was half-stated -- a name in code,
  the revision left to the hub.
- Correct fix must touch/change: the embedding service (state the revision
  and apply it), the router (pass a configured revision, warn when a model is
  unpinned), the router settings (one optional validated setting).
- Must not change: the FAQ clustering port, route definitions, thresholds,
  `local_files_only` at any load site, `graphiti-wrapper`,
  `scripts/rag_learning.py`.

## Scope (this PR)

Ownership lane: memory/embedding
Slice phase: Production hardening
Max files: 6

1. `atlas_brain/services/embedding/sentence_transformer.py` -- the two
   constants, the constructor rule, the revision in the load log line.
2. `atlas_brain/config.py` -- `embedding_model` defaults to the constant; new
   `embedding_revision` with its validator.
3. `atlas_brain/services/intent_router.py` -- both loads build the service
   through one helper that passes the revision and warns when it is unpinned.
4. `tests/test_embedding_model_revision.py` (new).
5. `.github/workflows/atlas_real_package_tests.yml` -- the new test file joins
   the job's path triggers.

### Review Contract

- Acceptance criteria (ids are the contract's):
  - C1. `test_the_revision_is_written_in_one_python_file`,
    `test_the_router_setting_defaults_to_the_one_model_constant`.
  - C2. `test_a_default_service_loads_the_pinned_revision`,
    `test_the_shared_service_is_the_default_model_at_the_pin`,
    `test_the_router_loads_the_pinned_revision_by_default` (sync and async
    load).
  - C3. `TestPinnedRevisionRealModel` (marked `real_packages`): the default
    model loads and embeds at the pin; an unknown revision fails to load.
  - C4. `test_a_caller_given_revision_reaches_the_package_unchanged`,
    `test_the_setting_revision_reaches_the_package_unchanged`, each for the
    default model and another model.
  - C5. `test_another_model_with_no_revision_is_requested_by_name_only`,
    `test_the_router_warns_once_for_another_model_with_no_revision`.
  - C6. `test_the_setting_accepts_a_full_commit_id`,
    `test_the_setting_rejects_anything_else`,
    `test_the_setting_admits_exactly_the_full_commit_ids_in_the_grammar`
    (character families x lengths x wrappers, with an oracle that restates F3
    without a regular expression),
    `test_the_setting_is_read_from_its_environment_variable`.
  - C7. `tests/test_atlas_content_ops_infrastructure.py` passes unchanged.
  - R5. `test_the_load_log_line_names_the_revision`.
- Reachability proof: the router's two load paths are driven end to end in C2
  with only the third-party package replaced; C3 runs in the
  `atlas-real-package-tests` job on this PR.
- Affected surfaces: intent routing and repetition detection inputs; one new
  setting; one log line; one warning.
- Risk areas: a machine whose cache holds another revision downloads the
  pinned one on first load.
- Config and deployment (R11, R12): the new setting is a typed field with a
  default (unset) and a description; nothing reads the environment directly.
  No deployment order. To run the router at another revision, set
  `ATLAS_INTENT_ROUTER_EMBEDDING_REVISION`; to undo the pin entirely, revert
  this PR. The unit tests in the new file run in the unit gate; its
  `real_packages` tests are found by marker in `atlas-real-package-tests`.
- Reviewer rules triggered: R2, R9, R11, R12.

### Closure declarations

- **Load sites: OPEN, DERIVED.** The rule is in
  `SentenceTransformerEmbedding.__init__`, which every load site goes through,
  so coverage does not depend on a list. An unlisted caller: default model
  with no revision gets the pin; a given revision is kept; another model with
  no revision loads by name.
- **Accepted revision values: CLOSED, DERIVED.** The strings that fully match
  40 lowercase hex characters, decided by `validate_embedding_revision`.
  Everything else fails settings validation.

### Boundary-change enumeration

One new admission rule: `IntentRouterConfig.embedding_revision`. Probed on
both sides in C6: a full id passes; a branch name, a tag, a 7- and 39-character
hash, 41 characters, uppercase, a non-hex character, the empty string, a
leading space and a trailing newline are rejected.

### Deployed-config probing

The pinned revision equals the snapshot in this machine's model cache, which
the running service uses, and the model hub's current latest revision for the
model (read from the hub's model API on 2026-12-29). Deploy needs no download
here.

### Files touched

- `.github/workflows/atlas_real_package_tests.yml`
- `atlas_brain/config.py`
- `atlas_brain/services/embedding/sentence_transformer.py`
- `atlas_brain/services/intent_router.py`
- `plans/PR-Embedding-Model-Revision.md`
- `tests/test_embedding_model_revision.py`

## Mechanism

`sentence_transformer.py` defines `DEFAULT_EMBEDDING_MODEL` and
`DEFAULT_EMBEDDING_REVISION`. The constructor sets the revision to the pin
when none is given and the model is the default one. `load()` already passes a
non-`None` revision to the package; its log line now names it, or `unpinned`.

`config.py` imports the model constant for the setting's default and adds
`embedding_revision`, validated with `re.fullmatch` so a trailing newline does
not pass.

`intent_router.py` builds its service in `_new_embedder`, used by `load()` and
`load_sync()`. It passes the setting and, when the service ends up with no
revision, logs one warning naming the model.

mechanism: constructor default plus a typed, validated setting | strongest
available at this owner: the same | justified.

restriction: revision must be a full commit id | a tag or branch can be moved
on the hub | kept. No other restriction is added.

## Intentional

- **The rule is in the constructor, not at each caller.** New callers are
  covered without knowing about it.
- **The warning is the router's, not the service's.** Only the router's model
  comes from a setting; the FAQ port and tests that build other models would
  otherwise warn for no reason.
- **Tests replace only the third-party package.** They assert what Atlas asked
  that package to load, which is the external boundary.

## Deferred

- Loading the shared service so repetition detection gets an embedder.
  Follow-up: its own contract.
- `graphiti-wrapper` model revision. Follow-up: separate slice.
- Whether production loads should refuse the network.

Parked hardening: none.

## Verification

- `tests/test_embedding_model_revision.py`: 28 passed, 2 skipped in the
  ordinary run (the 2 are the `real_packages` tests).
- Real model on CPU from the local cache: the `real_packages` tests of the
  three marked files, 7 passed.
- Mutations, each restored afterwards: constructor never applies the pin (5
  fail); pin applied to every model (3 fail); router drops the setting (2
  fail); validator switched to `re.match` with `^...$` (2 fail: the trailing
  newline example and the grammar test); validator also allows uppercase (2
  fail).
- `python scripts/check_guard_class_closure.py --base origin/main --strict`:
  passes with the grammar test; it flagged `atlas_brain/config.py` without
  it.
- `tests/test_intent_router.py` fails the same 12 tests with and without the
  change in the ordinary run, and the same 3 on the real model; all 12 are in
  `tests/unit_gate_baseline.txt`.
- Maturity ratchet for `atlas_brain/services/embedding`: passed.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_real_package_tests.yml` | 2 |
| `atlas_brain/config.py` | 24 |
| `atlas_brain/services/embedding/sentence_transformer.py` | 19 |
| `atlas_brain/services/intent_router.py` | 25 |
| `plans/PR-Embedding-Model-Revision.md` | 182 |
| `tests/test_embedding_model_revision.py` | 297 |
| **Total** | **549** |
