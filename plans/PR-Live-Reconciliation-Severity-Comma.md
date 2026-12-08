# PR-Live-Reconciliation-Severity-Comma

## Why this slice exists

Owned PR #2577 fixed and resolved its one Codex finding, but the required
trusted-base `live-reconciliation` check stays red. The thread's GitHub
`bodyText` is a bounded title followed by
`R1 (MAJOR), scripts/_mcp_tool_registrations.py:21–23: detail`. The complete
rule-label grammar admits a dash, a colon or whitespace after a balanced
severity, but not a comma. The checker therefore reports the thread as an
unparseable trusted-bot review title, which no PR-body disposition can cover.
`update_pr_body.sh` also refuses to publish #2577's updated body while the
check is red. This is a defect in the CI parser, like #2485 (severity-colon)
and #2507 (severity-less colon), so it is fixed at the parser rather than
worked around in #2577.

A replay of the parser over every Codex review thread on the last 150 PRs
(669 threads) found 2 unparseable titles: this comma form, and one thread on
#2555 that carries no rule label at all. The second is not a grammar gap and
stays fail-closed. With this change, exactly one of the 669 decisions changes:
#2577's thread now yields its title.

### Problem-derived contract

- Root cause: `_LEGACY_COMPLETE_RULE_LABEL_RE` lists the separators the
  trusted connector puts between a balanced severity and its detail (dash,
  colon, whitespace) and omits the comma it also emits.
- The correct fix must touch: that one severity-separator alternation, the
  single grammar both line-start labels and inline title stops derive from.
  It should admit a comma immediately after the severity when whitespace and
  nonempty detail follow.
- Must not change: trusted bot identities, the defined rule-ID set,
  severity-less colon handling (line-start only), the potential-evidence and
  Unicode boundary recognizers, open-thread blocking, current-head review
  freshness, disposition correlation, workflows, or any product code.

## Scope (this PR)

Ownership lane: workflow/live-reconciliation-severity-comma
Slice phase: Workflow/process
Max files: 3

1. Add `,\s+\S` to the severity-qualified separator alternatives in
   `scripts/check_ai_reconciliation_live.py`.
2. Test the real connector body from #2577, plus a generated separator
   matrix with a spec-derived oracle, in
   `tests/test_check_ai_reconciliation_live.py`.

### Review Contract

- **The real producer body correlates.** #2577's exact thread text (title,
  comma label, `AGENTS.md reference:` and `Useful?` tail) yields the title,
  and `evaluate` passes with a matching disposition. Settled by
  `test_severity_comma_rule_label_from_the_connector_correlates_its_title`.
- **The separator class is closed by a generated oracle.** Rule references
  (`R1`, `R14`, `R1/R13`) x severities (`MAJOR`, `BLOCKER`, `P2`) x
  containers (adjacent, adjacent with the connector tail, inline) x 15
  separator families. The oracle comes from the producer grammar, not the
  implementation. A balanced severity followed by a dash, colon, comma or
  whitespace separator, then nonempty detail, is evidence, so `evaluate`
  passes. A separator without detail, a comma not followed by whitespace,
  and doubled or mixed separators (`,,` and `,:`) are not evidence, so the
  thread stays unparseable and `evaluate` fails. Settled by
  `test_severity_label_separators_follow_a_spec_derived_oracle`.
- **Mutants.** Each of these fails at least one of the two tests:
  - the change reverted;
  - `,\s*\S` (no whitespace required);
  - `,\s*` (no detail required);
  - the comma admitted at line start only.
- **Everything else unchanged.** The other 105 tests in the file pass, and
  the 669-thread replay changes no other decision.
- Reachability: GitHub review `bodyText` -> `_evidenced_root_decision` ->
  `evaluate` -> the required `live-reconciliation` result. After merge, the
  observable result is a green trusted-base check on #2577.
- Affected surfaces: the trusted CI parser and its unit tests.
- Risk areas: false acceptance of malformed review history, or false
  rejection of valid trusted history.
- Reviewer rules triggered: R1, R2, R10, R12, R13, R14.

### Boundary-change enumeration and closure declaration

- Decision seam: `_LEGACY_COMPLETE_RULE_LABEL_RE` (and the
  `_COMPLETE_RULE_LABEL_RE` / `_REVIEW_TITLE_STOP_RE` it feeds) is the only
  grammar that admits rule evidence for a review title.
- **Inputs are open producer text. The accepted grammar is closed.** Its
  added finite form is a balanced severity, a comma, whitespace, and a
  nonempty detail token.
- **Inline admission is intentional.** Like the dash, colon and whitespace
  forms, the comma form carries a balanced severity, which distinguishes it
  from title prose. The severity-less colon stays line-start only. A short
  inline title is still refused by the bounded-title minimum.
- **Every other shape defaults to no decision.** This includes a bare or
  trailing comma, a comma glued to its detail, and doubled or mixed
  separators. No decision is the safe side: a false reconciliation could
  hide a real review finding.

### Deployed-config probing

N/A: no configuration or environment change. The trusted bot allowlist and
the trusted-base checkout are outside this diff.

### Files touched

- `plans/PR-Live-Reconciliation-Severity-Comma.md`
- `scripts/check_ai_reconciliation_live.py`
- `tests/test_check_ai_reconciliation_live.py`

## Mechanism

- Title admission stays evidence-gated. A bounded title needs a complete
  adjacent or inline rule label.
- The severity branch gains one separator alternative, a comma followed by
  whitespace and a nonempty token. Everything downstream (bounded roots,
  potential-evidence gating, terminal malformation, disposition correlation)
  uses the grammar unchanged.
- `mechanism: one complete-label regex for a closed lexical token grammar |
  strongest available (the producer text is free-form review prose with no
  structured API) | justified`.
- `restriction: a comma separator must be followed by whitespace and detail |
  kept: without it a truncated label (R1 (MAJOR),) would admit the title with
  no rule evidence`.

## Intentional

- No producer-specific allowlist or PR-body exception: the grammar is the
  durable source of admission.
- No workflow edit. The required check runs trusted base code, so this PR
  merges before #2577's check is re-run.
- No structure is required after the comma (for example `path:lines:`). The
  existing whitespace separator already admits any detail, so requiring a
  location after a comma would be stricter for no gain.

## Deferred

- The #2555 thread with no rule label is not a grammar gap and stays
  fail-closed.
- Parked hardening: none.

## Verification

- `pytest tests/test_check_ai_reconciliation_live.py` and
  `pytest tests/test_audit_ai_reconciliation.py`.
- `py_compile`, Ruff and `git diff --check`.
- The 669-thread replay of old and new parsers.
- The four grammar mutants.
- After merge: re-run #2577's `live-reconciliation` check. Rollback is a
  revert of this commit, with no customer, financial or persistent-data
  effect.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Live-Reconciliation-Severity-Comma.md` | 157 |
| `scripts/check_ai_reconciliation_live.py` | 2 |
| `tests/test_check_ai_reconciliation_live.py` | 92 |
| **Total** | **251** |
