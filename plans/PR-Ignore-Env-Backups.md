# PR-Ignore-Env-Backups

## Why this slice exists

This repository is public. Its ignore rules cover the live env file, the
local override and one family of backups (names starting with
".env.bak-preflag-"). Operators also keep dated backups whose names start
with ".env.bak-" followed by anything else, and a Tailscale env file named
".env.tailscale". Neither is ignored, so both show up as untracked files in
the main checkout: on 2026-12-27 it held seven files matching these names,
and the rules on the main branch ignored one of them. A broad add (all files,
or the current directory) would stage the other six, and a push would publish
credentials.

Introducing condition: the ignore list was written for one backup naming
scheme and never widened when a second scheme came into use.

### Problem-derived contract

- Root cause: the backup rule names one prefix (preflag) instead of the
  backup family, and no rule names the Tailscale env file.
- Correct fix must touch/change: `.gitignore`, so that every file whose name
  starts with ".env.bak-" and every file named ".env.tailscale" is ignored at
  any depth.
- Must not change: the tracked example env files (three files whose names end
  in ".env.example") must stay tracked and unignored; no file is deleted,
  moved or rewritten; no history is rewritten; no other ignore rule changes.

## Scope (this PR)

Ownership lane: security/secret-hygiene
Slice phase: Workflow/process

1. `.gitignore` gains two rules next to the existing env rules: one for names
   starting with ".env.bak-" and one for ".env.tailscale".

### Review Contract

- Acceptance criteria:
  1. A dated backup name, a named backup name and the Tailscale env file are
     ignored on this branch and not ignored under the rules on the main
     branch -- settled by the two check-ignore runs recorded under
     Verification.
  2. Example env files and look-alike names stay unignored -- settled by the
     same run, which lists seven names that must not match.
  3. No tracked file matches either new rule -- settled by listing tracked
     files against both patterns (no output).
- Reachability proof: git reads `.gitignore` at the repository root for every
  status and add in every checkout and worktree of this repository.
- Affected surfaces: `.gitignore` only.
- Risk areas: a rule that is too wide would hide a file that should be
  tracked; a rule that is too narrow would leave a backup scheme uncovered.
  Both directions are probed under Verification.
- Reviewer rules triggered: R2.

### Boundary-change enumeration

The two new rules are a deny-list by file name.

- Must match: names starting with ".env.bak-" (dated, named, the existing
  preflag family, and the bare prefix), and the exact name ".env.tailscale",
  at the root and in subdirectories.
- Must not match: names ending in ".env.example", ".env.tailscale.example",
  ".envrc", a name that only contains "env.bak-" without the leading dot, and
  a name that continues past ".env.bak" without the hyphen.

### Deployed-config probing

N/A - no deployed configuration is read or changed.

### Files touched

- `.gitignore`
- `plans/PR-Ignore-Env-Backups.md`

## Mechanism

Two lines are added under the existing preflag backup rule. Neither has a
leading slash, so git applies each at every directory level. The second is an
exact file name, not a prefix, so a future example file for it stays visible.

## Intentional

- The existing preflag rule is left in place although the new backup rule
  covers it: the diff stays additive and no reviewer has to prove a removal
  is safe.
- The Tailscale rule is an exact name, not a prefix: a prefix would also hide
  a future example file that should be tracked.
- No broader rule for every name starting with ".env." was added: it would
  hide the three tracked example files from status the moment one is renamed,
  and would need negation rules to stay correct.
- This PR does not touch the files themselves or any history. Whether the
  credentials in them need rotating is a separate operator decision.

## Deferred

- None.

Parked hardening: none.

## Verification

- check-ignore with the no-index option on this branch: seven names that must
  match are ignored (three backup names, the bare prefix, the Tailscale file,
  and one of each in a subdirectory); seven names that must not match are not
  ignored (three example env files, ".env.tailscale.example", ".envrc",
  "env.bak-notes.md", "docs/.env.bakery").
- The same names against the main branch's rules in an empty scratch
  repository: the dated backup, the named backup, the subdirectory backup and
  the Tailscale file are not ignored; the preflag backup is.
- Tracked files matched against both patterns: no output.
- The seven real files in the main checkout, by name only: the main branch's
  rules ignore one and leave six unignored; with this change a status check
  in that checkout lists none of them.

## Estimated diff size

| File | LOC |
|---|---:|
| `.gitignore` | 2 |
| `plans/PR-Ignore-Env-Backups.md` | 122 |
| **Total** | **124** |
