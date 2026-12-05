from __future__ import annotations

import errno
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
import time

from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "codex_wake_run.py"
SPEC = importlib.util.spec_from_file_location("codex_wake_run", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)

THREAD_A = "01a0bfda-9ffb-7873-a20f-b085a7ae0a92"
THREAD_B = "01a0bfd5-3b96-7701-b18f-0278ff55548d"


def _thread_file(state_dir: Path, codex_home: str | None = None) -> Path:
    """The thread file the runner uses for this profile (default: no arguments).

    The wake harness runs with --repo-dir <tmp>/repo beside <tmp>/state, so that
    is the working directory a relative home would resolve against.
    """
    return runner.profile_thread_path(
        state_dir,
        "slice-123",
        runner.resolve_profile(
            codex_home=codex_home, agent_home=None, cwd=state_dir.parent / "repo"
        ),
    )


def _stale_file(state_dir: Path, codex_home: str | None = None) -> Path:
    path = _thread_file(state_dir, codex_home)
    return path.with_name(path.name + ".stale")


def _fake_codex(tmp_path: Path, *, thread_id: str, exit_code: int = 0) -> tuple[Path, Path]:
    """Install a stand-in for the Codex CLI.

    Codex is a third-party binary, so this is the one real external boundary in
    the wake path. The stand-in records the argv and cwd it was actually
    invoked with, which is what the argv-shape assertions read, and emits the
    same JSONL envelope the real CLI emits under --json.
    """
    record = tmp_path / "invocation.json"
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"record = {str(record)!r}\n"
        "payload = {\n"
        "    'argv': sys.argv[1:],\n"
        "    'cwd': os.getcwd(),\n"
        "    'stdin': sys.stdin.read(),\n"
        "    'codex_home': os.environ.get('CODEX_HOME'),\n"
        "    'home': os.environ.get('HOME'),\n"
        "}\n"
        "with open(record, 'w', encoding='utf-8') as handle:\n"
        "    json.dump(payload, handle)\n"
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {thread_id!r}}}))\n"
        "print(json.dumps({'type': 'item.completed',"
        " 'item': {'id': 'item_0', 'type': 'agent_message', 'text': 'ok'}}))\n"
        "print(json.dumps({'type': 'turn.completed',"
        " 'usage': {'input_tokens': 29048, 'cached_input_tokens': 0, 'output_tokens': 5}}))\n"
        f"sys.exit({exit_code})\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return fake, record


def _run(
    tmp_path: Path,
    *,
    fake: Path,
    watcher_id: str = "slice-123",
    prompt: str = "wake prompt",
    sandbox: str | None = None,
    repo_dir: Path | None = None,
    state_dir: Path | None = None,
) -> int:
    argv = [
        "--watcher-id",
        watcher_id,
        "--repo-dir",
        str(repo_dir if repo_dir is not None else (tmp_path / "repo")),
        "--state-dir",
        str(state_dir if state_dir is not None else (tmp_path / "state")),
        "--codex-bin",
        str(fake),
    ]
    if sandbox is not None:
        argv.extend(["--sandbox", sandbox])

    class _Stdin:
        @staticmethod
        def read() -> str:
            return prompt

    original = sys.stdin
    sys.stdin = _Stdin()  # type: ignore[assignment]
    try:
        return runner.main(argv)
    finally:
        sys.stdin = original


@pytest.fixture()
def repo_dir(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    return path


def test_source_has_no_merge_or_push_command() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "shell=True" not in source
    for forbidden in ("gh pr merge", "gh pr close", "--delete-branch", "git push"):
        assert forbidden not in source


def test_fresh_wake_argv_shape(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake) == 0

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert argv == ["exec", "--json", "-c", 'sandbox_mode="workspace-write"', "-"]


def test_resume_wake_argv_shape(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (_thread_file(state_dir)).write_text(THREAD_A + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake) == 0

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert argv == [
        "exec",
        "resume",
        THREAD_A,
        "--json",
        "-c",
        'sandbox_mode="workspace-write"',
        "-",
    ]


def test_resume_never_passes_cd_or_sandbox_flags() -> None:
    """`codex exec resume` on 0.155.1 accepts neither -C/--cd nor -s/--sandbox."""
    argv = runner.build_argv(codex_bin="codex", thread_id=THREAD_A, sandbox="read-only")

    for rejected in ("-C", "--cd", "-s", "--sandbox", "--ask-for-approval"):
        assert rejected not in argv


def test_fresh_argv_also_avoids_the_flag_that_broke_the_old_runner() -> None:
    argv = runner.build_argv(codex_bin="codex", thread_id=None, sandbox="read-only")

    assert "--ask-for-approval" not in argv


def test_repo_dir_is_passed_as_cwd_on_both_paths(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"

    assert _run(tmp_path, fake=fake) == 0
    fresh_cwd = json.loads(record.read_text(encoding="utf-8"))["cwd"]

    assert (_thread_file(state_dir)).read_text(encoding="utf-8").strip() == THREAD_A
    assert _run(tmp_path, fake=fake) == 0
    resume_payload = json.loads(record.read_text(encoding="utf-8"))

    assert Path(fresh_cwd).resolve() == repo_dir.resolve()
    assert Path(resume_payload["cwd"]).resolve() == repo_dir.resolve()
    assert "resume" in resume_payload["argv"]


def test_sandbox_default_is_workspace_write(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake) == 0

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert 'sandbox_mode="workspace-write"' in argv
    assert 'sandbox_mode="danger-full-access"' not in argv


def test_explicit_sandbox_reaches_codex(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake, sandbox="read-only") == 0

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert 'sandbox_mode="read-only"' in argv


def test_thread_id_round_trip(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    thread_path = _thread_file(tmp_path / "state")

    assert _run(tmp_path, fake=fake) == 0
    assert thread_path.read_text(encoding="utf-8").strip() == THREAD_A

    assert _run(tmp_path, fake=fake) == 0
    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert argv[:3] == ["exec", "resume", THREAD_A]


def test_prompt_reaches_codex_on_stdin(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake, prompt="address the new review thread") == 0

    assert json.loads(record.read_text(encoding="utf-8"))["stdin"] == (
        "address the new review thread"
    )


@pytest.mark.parametrize(
    "stored",
    [
        "",
        "   \n",
        "not-a-uuid",
        "--dangerously-bypass-approvals-and-sandbox",
        f"{THREAD_A} extra",
        f"{THREAD_A}/../../etc/passwd",
        "x" * 300,
    ],
)
def test_rejects_malformed_thread_id(
    tmp_path: Path, repo_dir: Path, stored: str
) -> None:
    """A bad stored id degrades to a fresh thread, never into argv."""
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_B)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (_thread_file(state_dir)).write_text(stored, encoding="utf-8")

    assert _run(tmp_path, fake=fake) == 0

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert "resume" not in argv
    assert stored.strip() not in argv
    # The fresh run repairs the file with the real id it just started.
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_B


def test_trailing_newline_thread_id_is_accepted(tmp_path: Path, repo_dir: Path) -> None:
    """The stored id is stripped before matching, so a newline is not a reject."""
    assert runner.valid_thread_id(THREAD_A)
    assert not runner.valid_thread_id(THREAD_A + "\n")

    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (_thread_file(state_dir)).write_text(f"{THREAD_A}\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake) == 0

    assert json.loads(record.read_text(encoding="utf-8"))["argv"][:3] == [
        "exec",
        "resume",
        THREAD_A,
    ]


def test_thread_id_is_read_inside_the_lock(tmp_path: Path, repo_dir: Path) -> None:
    """Regression for the stale-read interleaving.

    Process B reads the thread file before A has written it, A records a new
    id and releases, then B acquires the lock. If B used its pre-lock read it
    would start a second thread and overwrite A's id, breaking the
    one-thread-per-watcher contract even though both respected the lock.
    """
    # The fake reports the same id the wake resumes: this test is about lock
    # ordering, and a mismatched id is refused by a separate rule.
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    lock_path = state_dir / "slice-123.codex-wake.lock"

    # Stand in for "A finished while B was blocked": the id appears after B
    # would have taken its pre-lock read, but before B can take the lock.
    real_flock = fcntl.flock

    def flock_then_publish(fileno: int, operation: int) -> None:
        real_flock(fileno, operation)
        if operation & fcntl.LOCK_EX and not thread_path.exists():
            thread_path.write_text(THREAD_A + "\n", encoding="utf-8")

    original = runner.fcntl.flock
    runner.fcntl.flock = flock_then_publish
    try:
        assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0
    finally:
        runner.fcntl.flock = original
        lock_path.unlink(missing_ok=True)

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert argv[:3] == ["exec", "resume", THREAD_A], (
        "the wake must use the id published before it took the lock"
    )


# The exact stderr codex-cli 0.155.1 prints for a resume against an id it has
# no rollout for. Captured from a real run, not invented.
def missing_session_stderr(thread_id: str) -> str:
    """The exact stderr codex-cli 0.155.1 prints for an unknown session.

    Parameterized by thread id because quarantine now requires the diagnostic
    to name the thread being resumed; a message about some other thread is not
    evidence about this one.
    """
    return (
        "Error: thread/resume: thread/resume failed: no rollout found for "
        f"thread id {thread_id} (code -32600)"
    )


def _failing_codex(tmp_path: Path, *, stderr_text: str, name: str = "fake-codex") -> Path:
    fake = tmp_path / name
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdin.read()\n"
        f"sys.stderr.write({stderr_text!r} + '\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return fake


def test_confirmed_missing_session_quarantines_the_id(
    tmp_path: Path, repo_dir: Path
) -> None:
    """A cleared or foreign session must not wedge every future wake."""
    fake = _failing_codex(tmp_path, stderr_text=missing_session_stderr(THREAD_A))
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    thread_path.write_text(THREAD_A + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 1

    assert not thread_path.exists()
    stale = _stale_file(state_dir)
    assert stale.read_text(encoding="utf-8").strip() == THREAD_A
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "quarantined" in log_text
    assert "no rollout found for thread" in log_text


@pytest.mark.parametrize(
    "stderr_text",
    [
        "Error: request failed: connection reset by peer",
        "Error: unauthorized: refresh your credentials",
        "Error: invalid config at ~/.codex/config.toml",
        "",
    ],
)
def test_transient_resume_failure_keeps_the_id(
    tmp_path: Path, repo_dir: Path, stderr_text: str
) -> None:
    """A network, auth, or config failure must not discard a valid session.

    Quarantining on any nonzero exit would permanently lose the PR arc this
    runner exists to preserve, so only a confirmed missing session qualifies.
    """
    fake = _failing_codex(tmp_path, stderr_text=stderr_text)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    thread_path.write_text(THREAD_A + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 1

    assert thread_path.read_text(encoding="utf-8").strip() == THREAD_A
    assert not (_stale_file(state_dir)).exists()
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "keeping the id" in log_text


def test_next_wake_after_quarantine_starts_fresh(tmp_path: Path, repo_dir: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (_thread_file(state_dir)).write_text(THREAD_A + "\n", encoding="utf-8")

    dead = _failing_codex(
        tmp_path, stderr_text=missing_session_stderr(THREAD_A), name="dead-codex"
    )
    assert _run(tmp_path, fake=dead, state_dir=state_dir) == 1

    fake, record = _fake_codex(tmp_path, thread_id=THREAD_B)
    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert "resume" not in argv, "the wake after a quarantine must start fresh"
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_B


def test_failed_resume_that_did_attach_keeps_the_id(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Only a resume that never attached is quarantined.

    A turn that started and then failed still owns a usable thread; discarding
    it would throw away the arc on any ordinary mid-turn error.
    """
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A, exit_code=4)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    thread_path.write_text(THREAD_A + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 4

    assert thread_path.read_text(encoding="utf-8").strip() == THREAD_A
    assert not (_stale_file(state_dir)).exists()


def test_thread_id_persists_when_the_turn_is_killed_mid_flight(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Codex creates the session at thread.started, before the turn ends.

    If the runner is killed, the unit stopped, or the host restarts between
    those points, an unrecorded id means the next wake starts a second thread
    and the arc is lost. So the id is written as soon as the event is consumed.
    """
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, signal, sys\n"
        "sys.stdin.read()\n"
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}))\n"
        "sys.stdout.flush()\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    state_dir = tmp_path / "state"

    _run(tmp_path, fake=fake, state_dir=state_dir)

    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A, "the id must survive a turn that never completed"


def test_codex_stderr_is_recorded_in_the_log(tmp_path: Path, repo_dir: Path) -> None:
    """stderr is captured for inspection, but must still reach the operator."""
    fake = _failing_codex(tmp_path, stderr_text="Error: something went wrong")

    assert _run(tmp_path, fake=fake) == 1

    log_text = (tmp_path / "state" / "slice-123.codex-wake.log").read_text(
        encoding="utf-8"
    )
    assert "codex stderr: Error: something went wrong" in log_text


def test_a_blocked_wake_waits_and_then_runs_its_own_turn(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrency is handled by waiting, not by handing the prompt away.

    There is no queue to strand: a wake that acquires the lock runs the prompt
    it was given.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    lock_path = state_dir / "slice-123.codex-wake.lock"

    holder = lock_path.open("w", encoding="utf-8")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    real_sleep = time.sleep
    released: list[bool] = []

    def releasing_sleep(seconds: float) -> None:
        if not released:
            released.append(True)
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
            holder.close()
        real_sleep(0.01)

    monkeypatch.setattr(runner.time, "sleep", releasing_sleep)

    assert _run(tmp_path, fake=fake, state_dir=state_dir, prompt="my own prompt") == 0

    assert released, "the test must have exercised the wait path"
    assert json.loads(record.read_text(encoding="utf-8"))["stdin"] == "my own prompt"


def test_lock_timeout_reports_failure_rather_than_dropping_the_wake(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "LOCK_WAIT_SECONDS", 0)
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    lock_path = state_dir / "slice-123.codex-wake.lock"

    with lock_path.open("w", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        assert _run(tmp_path, fake=fake, state_dir=state_dir) == runner.EXIT_LOCK_TIMEOUT

    assert not record.exists()
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "gave up" in log_text


def test_every_wake_that_gets_the_lock_runs_its_prompt(
    tmp_path: Path, repo_dir: Path
) -> None:
    """There is no skip path, so no state can suppress a wake.

    Burst coalescing was removed: it was an optimization this slice never
    required, and every version of it turned out to be able to drop a wake
    under some interleaving or clock change. Serializing on the lock makes the
    invariant checkable in one sentence.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    # Anything a previous design might have used to suppress this wake.
    for name in (
        "slice-123.codex-wake.completed",
        "slice-123.codex-wake.generation",
        "slice-123.codex-wake.pending",
    ):
        (state_dir / name).write_text(f"{time.time_ns() + 10**12}\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0

    assert record.exists(), "no leftover state may suppress a wake"


def test_a_backward_clock_cannot_suppress_a_wake(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression for the wall-clock ordering defect.

    An earlier design compared `time.time_ns()` stamps, so a completion
    recorded before a backward clock correction would silently skip the wake
    carrying the newer review prompt. Nothing orders wakes by time any more.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    future = time.time_ns() + 60 * 10**9
    (state_dir / "slice-123.codex-wake.completed").write_text(
        f"{future}\n", encoding="utf-8"
    )

    assert _run(tmp_path, fake=fake, state_dir=state_dir, prompt="the newest prompt") == 0

    assert json.loads(record.read_text(encoding="utf-8"))["stdin"] == "the newest prompt"


def test_an_unwritable_audit_path_does_not_fail_a_completed_turn(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression for the post-turn audit write.

    Codex may already have edited files, pushed, or commented. Failing the wake
    because the diagnostic copy of its message could not be written would make
    the caller retry and repeat those side effects.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    # An unwritable audit path: replaced by a directory.
    (state_dir / "slice-123.codex-wake.last.md").mkdir()

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0

    assert record.exists(), "the turn must still have run"
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "not being failed for this" in log_text
    # The message still reaches the operator through the log.
    assert "agent message: ok" in log_text


def test_zero_exit_without_a_thread_event_is_a_protocol_failure(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Success with no thread id would silently forfeit continuity."""
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    state_dir = tmp_path / "state"

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == runner.EXIT_NO_THREAD_EVENT

    assert not (_thread_file(state_dir)).exists()
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "emitted no valid thread.started event" in log_text


def test_zero_exit_with_a_malformed_thread_id_is_a_protocol_failure(
    tmp_path: Path, repo_dir: Path
) -> None:
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'not-a-uuid'}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

    assert _run(tmp_path, fake=fake) == runner.EXIT_NO_THREAD_EVENT


def test_atomic_write_flushes_the_file_and_its_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thread id must survive a host restart, not only process death.

    `os.replace` makes the swap atomic but says nothing about when the bytes or
    the directory entry reach disk. Without both flushes a power loss can leave
    the id missing and the next wake starts a second thread.
    """
    synced: list[str] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        try:
            synced.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        except OSError:  # pragma: no cover - defensive
            synced.append("unknown")
        real_fsync(fd)

    monkeypatch.setattr(runner.os, "fsync", recording_fsync)
    runner._atomic_write(tmp_path / "sub" / "value", "payload\n")

    assert (tmp_path / "sub" / "value").read_text(encoding="utf-8") == "payload\n"
    assert "file" in synced, "the staged file must be flushed"
    assert "dir" in synced, "the rename is directory metadata and needs its own flush"


def test_atomic_write_leaves_no_staged_file(tmp_path: Path) -> None:
    target = tmp_path / "value"
    runner._atomic_write(target, "payload\n")

    assert [q.name for q in tmp_path.iterdir()] == ["value"]


def test_codex_child_is_asked_to_die_with_the_runner(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A killed runner releases the lock, so its child must not outlive it.

    Otherwise an orphan keeps editing the checkout while a later wake acquires
    the lock and starts another turn against the same thread. A signal handler
    cannot cover a SIGKILLed parent; the kernel's parent-death signal can.
    """
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)
    captured: dict[str, object] = {}
    real_popen = runner.subprocess.Popen

    def recording_popen(argv: list[str], **kwargs: object) -> object:
        captured["preexec_fn"] = kwargs.get("preexec_fn")
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", recording_popen)

    assert _run(tmp_path, fake=fake) == 0

    assert callable(captured["preexec_fn"]), "a pre-exec hook must be installed"


def test_parent_death_support_is_probed_in_the_parent(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unavailable kernel feature must be logged, not silently skipped.

    The probe cannot report from the pre-exec hook, which runs after fork.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    monkeypatch.setattr(
        runner, "parent_death_signal_support", lambda: (None, "no libc here")
    )
    captured: dict[str, object] = {}
    real_popen = runner.subprocess.Popen

    def recording_popen(argv: list[str], **kwargs: object) -> object:
        captured["preexec_fn"] = kwargs.get("preexec_fn")
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", recording_popen)

    assert _run(tmp_path, fake=fake, state_dir=tmp_path / "state") == 0

    assert record.exists(), "the wake must still run without the kernel feature"
    # The hook is installed regardless: the orphan check does not depend on the
    # kernel facility, only the death signal does.
    assert callable(captured["preexec_fn"])
    log_text = (tmp_path / "state" / "slice-123.codex-wake.log").read_text(
        encoding="utf-8"
    )
    assert "no libc here" in log_text
    assert "cannot signal this Codex process" in log_text


def test_die_with_parent_sets_the_parent_death_signal() -> None:
    """Exercised in a real child, because it only takes effect after fork."""
    probe = (
        "import ctypes, os, signal, sys;"
        "libc = ctypes.CDLL('libc.so.6', use_errno=True);"
        # PR_GET_PDEATHSIG == 2; read it back into a buffer.
        "out = ctypes.c_int(0);"
        "rc = libc.prctl(2, ctypes.byref(out), 0, 0, 0);"
        "sys.exit(0 if rc == 0 and out.value == int(signal.SIGTERM) else 1)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        preexec_fn=runner.make_die_with_parent(os.getpid()),
        check=False,
    )

    assert result.returncode == 0, "the child should carry PDEATHSIG=SIGTERM"


def test_hook_refuses_to_exec_when_already_reparented(tmp_path: Path) -> None:
    """Regression for the window between fork and setting the death signal.

    If the runner dies in that window the kernel has already reparented the
    child, and setting the flag afterwards delivers nothing because it is not
    retroactive. The hook compares against the pid captured before the fork
    and leaves rather than exec'ing Codex into an orphan.
    """
    evidence = tmp_path / "exec_happened.txt"
    # A pid that is not this child's parent stands in for "already reparented".
    hook = runner.make_die_with_parent(expected_ppid=os.getpid() + 1_000_000)

    result = subprocess.run(
        [sys.executable, "-c", f"open({str(evidence)!r}, 'w').write('ran')"],
        preexec_fn=hook,
        check=False,
    )

    assert not evidence.exists(), "the child must not reach exec once orphaned"
    assert result.returncode != 0


def test_hook_execs_normally_when_the_parent_is_still_alive(
    tmp_path: Path,
) -> None:
    """The other side of that boundary: a live parent must not block exec."""
    evidence = tmp_path / "exec_happened.txt"
    hook = runner.make_die_with_parent(expected_ppid=os.getpid())

    result = subprocess.run(
        [sys.executable, "-c", f"open({str(evidence)!r}, 'w').write('ran')"],
        preexec_fn=hook,
        check=False,
    )

    assert result.returncode == 0
    assert evidence.read_text(encoding="utf-8") == "ran"


def test_unusable_thread_path_refuses_before_launching_codex(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: a turn whose id cannot be kept must not happen at all.

    Discovering it afterwards means Codex has already edited files while
    nothing can resume the arc, so every retry repeats that work.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (_thread_file(state_dir)).mkdir()  # not a regular file

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == runner.EXIT_STATE_UNUSABLE

    assert not record.exists(), "Codex must not be launched at all"
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "refusing to start a turn" in log_text
    assert "safe to retry" in log_text


def test_thread_path_problem_accepts_a_usable_path(tmp_path: Path) -> None:
    """The other side of that boundary, and it must leave no probe behind."""
    assert runner.thread_path_problem(tmp_path / "sub" / "w.codex-thread") is None
    assert list((tmp_path / "sub").iterdir()) == []


def test_thread_path_problem_names_a_directory(tmp_path: Path) -> None:
    target = tmp_path / "w.codex-thread"
    target.mkdir()

    problem = runner.thread_path_problem(target)

    assert problem is not None and "not a regular file" in problem


def test_a_persist_failure_mid_turn_is_a_controlled_outcome(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the path breaks after launch, the turn still finishes cleanly.

    Raising out of a running turn would abandon work that is already having
    effects, and leave a traceback instead of an actionable exit code.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    def exploding_write(path: Path, thread_id: str) -> None:
        raise OSError("the state directory went away")

    monkeypatch.setattr(runner, "write_thread_id", exploding_write)

    assert _run(tmp_path, fake=fake) == runner.EXIT_STATE_UNUSABLE

    assert record.exists(), "the turn itself still ran to completion"
    log_text = (tmp_path / "state" / "slice-123.codex-wake.log").read_text(
        encoding="utf-8"
    )
    assert "do not retry blindly" in log_text


def test_supervisor_is_interposed_between_the_runner_and_codex(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent-death signal reaches one pid; a process group covers a tree."""
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)
    captured: dict[str, object] = {}
    real_popen = runner.subprocess.Popen

    def recording_popen(argv: list[str], **kwargs: object) -> object:
        captured.setdefault("argv", argv)
        captured.setdefault("kwargs", kwargs)
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", recording_popen)

    assert _run(tmp_path, fake=fake) == 0

    argv = captured["argv"]
    assert "--supervise" in argv, "codex must be started under the supervisor"
    assert argv[argv.index("--supervise") + 1] == str(os.getpid())
    assert "--" in argv and argv[argv.index("--") + 1] == str(fake)
    # The lock descriptor is handed down so the group holds it.
    assert captured["kwargs"]["pass_fds"], "the wake lock fd must be inherited"


@pytest.mark.parametrize(
    "argv",
    [
        ["--supervise"],
        ["--supervise", "1"],
        ["--supervise", "1", "--"],
        ["--supervise", "not-a-pid", "--", "true"],
        ["--supervise", "1", "no-dashes", "true"],
    ],
)
def test_supervisor_entrypoint_rejects_a_malformed_invocation(
    argv: list[str],
) -> None:
    assert runner.main(argv) == 2


def test_supervise_rejects_an_empty_command() -> None:
    assert runner.supervise([], expected_ppid=os.getpid()) == 2


def test_supervisor_reports_a_missing_command_without_a_traceback(
    tmp_path: Path,
) -> None:
    """Run it as a real subprocess: setsid only works in a fresh process."""
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--supervise",
            str(os.getpid()),
            "--",
            str(tmp_path / "definitely-not-here"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "could not start" in result.stderr
    assert "Traceback" not in result.stderr


def test_supervisor_runs_its_command_and_returns_its_exit_code(
    tmp_path: Path,
) -> None:
    evidence = tmp_path / "ran.txt"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--supervise",
            str(os.getpid()),
            "--",
            sys.executable,
            "-c",
            f"open({str(evidence)!r}, 'w').write('ran'); raise SystemExit(7)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert evidence.read_text(encoding="utf-8") == "ran"
    assert result.returncode == 7, "the command's exit code must propagate"


def test_a_background_process_does_not_outlive_the_lock(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: the turn is not over when its own process exits.

    Codex can start a background command that survives it. Returning then
    would release the wake lock while that command is still editing the
    checkout, so the next wake could overlap it.
    """
    background_pid = tmp_path / "background.pid"
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(40)'],"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"open({str(background_pid)!r}, 'w').write(str(p.pid))\n"
        "sys.stdin.read()\n"
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}))\n"
        "print(json.dumps({'type': 'item.completed', 'item':"
        " {'id': 'i', 'type': 'agent_message', 'text': 'started something'}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    state_dir = tmp_path / "state"

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0

    pid = int(background_pid.read_text(encoding="utf-8"))
    assert not Path(f"/proc/{pid}").exists(), (
        "a process the turn left running must be stopped before the lock frees"
    )
    # The turn itself still succeeded and is still resumable.
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A


def test_a_clean_turn_is_not_slowed_by_the_drain(
    tmp_path: Path, repo_dir: Path
) -> None:
    """The other side: nothing left behind means nothing to wait for."""
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)

    started = time.monotonic()
    assert _run(tmp_path, fake=fake) == 0
    elapsed = time.monotonic() - started

    assert elapsed < runner.GROUP_DRAIN_SECONDS, (
        "a turn that left nothing running must not wait out the drain deadline"
    )


def test_scan_reports_what_it_could_not_read(tmp_path: Path) -> None:
    """A scan that read almost nothing must not look like an empty group."""
    scan = runner.scan_process_group(os.getpgid(0), exclude_pid=os.getpid())

    assert isinstance(scan.members, list)
    assert scan.unreadable >= 0 and scan.vanished >= 0


def test_reap_children_returns_zero_with_nothing_to_reap() -> None:
    """ChildProcessError is how the loop ends, not a failure to hide."""
    assert runner._reap_children() == 0


@pytest.mark.parametrize(
    ("stat_line", "expected"),
    [
        # comm is parenthesized and may contain spaces, parentheses and ") ".
        # Splitting on the first ") " reads the ppid as the pgid and silently
        # drops that process from a scan.
        ("4242 (worker) hidden) S 1000 7777 7777 0 -1", 7777),
        ("9 ((paren)) S 5 2121 2121", 2121),
        ("9 (a b c) S 5 3131 3131", 3131),
        ("1 (systemd) S 0 1 1 0 -1", 1),
        ("1 (comm) S 1 4242 0 0", 4242),
        ("", None),
        ("1 (x) S", None),
        ("1 (comm with spaces) S 1 notanumber", None),
    ],
)
def test_pgid_of_parses_every_comm_shape(
    stat_line: str, expected: int | None
) -> None:
    assert runner._pgid_of(stat_line) == expected


_SELF_NAMING_CHILD = """\
import signal
import sys

with open("/proc/self/comm", "w", encoding="utf-8") as handle:
    handle.write(sys.argv[1])
print("ready", flush=True)
signal.pause()
"""


def test_scan_finds_a_child_whose_name_contains_the_delimiter() -> None:
    """The parser bug, driven through a real process rather than a fixture.

    A process named "work) two more" stays in the group. If its stat line is
    mis-parsed it vanishes from the scan, and the drain then reports an empty
    group and releases the lock while it is still running.
    """
    # The child names itself through /proc/self/comm, so the name does not
    # depend on how the host packages any executable. It stays in this
    # process group (no new session) and stays alive until it is killed.
    #
    # Two words follow the delimiter on purpose. With one ("worker) hidden"),
    # a parse that stops at the first ")" reads the parent pid as the group,
    # and the parent (the test runner) IS the group whenever it leads its own
    # process group, so the bug would go unseen. With two, that parse reads
    # the state letter there, which never matches a group id.
    name = "work) two more"
    child = subprocess.Popen(
        [sys.executable, "-c", _SELF_NAMING_CHILD, name],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        # "ready" comes only after the rename, from a running process. If the
        # child fails first it exits, and this read sees end of file.
        assert child.stdout.readline() == "ready\n", "child did not rename itself"

        # The premise this test exists for: the delimiter is inside the
        # parenthesized comm field of a live process's stat line.
        comm = Path(f"/proc/{child.pid}/comm").read_text(encoding="utf-8")
        assert comm == f"{name}\n"
        stat_line = Path(f"/proc/{child.pid}/stat").read_text(encoding="utf-8")
        assert f"({name}) " in stat_line

        members = runner.process_group_members(
            os.getpgid(child.pid), exclude_pid=os.getpid()
        )

        assert child.pid in members, (
            "a process whose name contains the stat delimiter must still be found"
        )
    finally:
        child.kill()
        child.wait()
        if child.stdout is not None:
            child.stdout.close()


def test_process_group_members_excludes_the_caller(tmp_path: Path) -> None:
    pgid = os.getpgid(0)

    members = runner.process_group_members(pgid, exclude_pid=os.getpid())

    assert os.getpid() not in members


def test_process_group_members_of_an_unused_group_is_empty() -> None:
    # A pgid that cannot be in use: larger than the configured pid ceiling.
    assert runner.process_group_members(2**31 - 1, exclude_pid=os.getpid()) == []


def test_supervisor_handlers_are_installed_before_the_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for the spawn-to-handler window.

    If the runner dies after Codex starts but before the handlers exist, the
    parent-death signal takes its default action and kills only the
    supervisor. Codex survives without the lock descriptor, so the next wake
    can overlap it in the same checkout.
    """
    order: list[str] = []
    real_signal = runner.signal.signal
    real_popen = runner.subprocess.Popen

    def recording_signal(sig: int, handler: object) -> object:
        if sig in (runner.signal.SIGTERM, runner.signal.SIGINT, runner.signal.SIGHUP):
            order.append(f"handler:{sig}")
        return real_signal(sig, handler)

    def recording_popen(argv: list[str], **kwargs: object) -> object:
        order.append("spawn")
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(runner.signal, "signal", recording_signal)
    monkeypatch.setattr(runner.subprocess, "Popen", recording_popen)
    monkeypatch.setattr(runner.os, "setsid", lambda: None)
    monkeypatch.setattr(runner, "drain_process_group", lambda **kwargs: None)

    exit_code = runner.supervise(
        [sys.executable, "-c", "pass"], expected_ppid=os.getppid()
    )

    assert exit_code == 0
    assert "spawn" in order
    assert order.index("spawn") > 0, "no handler was installed before the spawn"
    first_spawn = order.index("spawn")
    installed = [item for item in order[:first_spawn] if item.startswith("handler:")]
    assert len(installed) == 3, "all three termination signals must be covered first"


@pytest.mark.parametrize("shape", ["under-a-file", "unwritable-parent"])
def test_an_unusable_state_directory_exits_cleanly(
    tmp_path: Path, repo_dir: Path, shape: str
) -> None:
    """The first filesystem touch must not be the one that tracebacks.

    It happens before the log and lock exist, so it cannot rely on their
    guards; the runner promises a controlled diagnostic exit either way.
    """
    if shape == "under-a-file":
        blocker = tmp_path / "a-regular-file"
        blocker.write_text("not a directory", encoding="utf-8")
        state_dir = blocker / "state"
    else:
        parent = tmp_path / "locked"
        parent.mkdir()
        parent.chmod(0o500)
        state_dir = parent / "state"

    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    try:
        assert (
            _run(tmp_path, fake=fake, state_dir=state_dir)
            == runner.EXIT_STATE_UNUSABLE
        )
    finally:
        if shape == "unwritable-parent":
            (tmp_path / "locked").chmod(0o700)

    assert not record.exists(), "Codex must not be launched"


def test_drain_does_not_claim_to_cover_escaped_descendants() -> None:
    """The claim and the mechanism have to match.

    A descendant that calls setsid leaves the process group, and nothing built
    from process groups can stop it. Saying otherwise in the one place a
    maintainer looks is how a false guarantee survives.
    """
    doc = runner.drain_process_group.__doc__ or ""

    assert "setsid" in doc
    assert "does NOT cover" in doc
    assert "cgroup" in doc or "systemd scope" in doc


@pytest.mark.parametrize("shape", ["fifo", "directory"])
def test_a_special_thread_file_is_rejected_without_being_opened(
    tmp_path: Path, repo_dir: Path, shape: str
) -> None:
    """Regression: the type check must precede the open, not follow it.

    A FIFO reports a zero size and blocks on open until a writer appears, so
    a later is_file() check never runs. A real wake would hang holding the
    wake lock and every later wake would wait or time out.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    target = _thread_file(state_dir)
    if shape == "fifo":
        os.mkfifo(target)
    else:
        target.mkdir()

    # The read must return rather than block; pytest-timeout is not assumed,
    # so a hang here shows up as the suite itself never finishing, which the
    # wake log assertion below would never reach.
    stored, reason = runner.read_thread_id(target)

    assert stored is None
    assert reason is not None and "not a regular file" in reason

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == runner.EXIT_STATE_UNUSABLE
    assert not record.exists(), "Codex must not be launched"


def test_a_symlinked_thread_file_is_judged_on_its_own(tmp_path: Path) -> None:
    """O_NOFOLLOW, so a link to a FIFO cannot smuggle the blocking open back in."""
    fifo = tmp_path / "target-fifo"
    os.mkfifo(fifo)
    link = tmp_path / "slice-123.codex-thread"
    link.symlink_to(fifo)

    stored, reason = runner.read_thread_id(link)

    assert stored is None
    assert reason is not None and "not a regular file" in reason


@pytest.mark.parametrize(
    "stderr_text",
    [
        "Error: MCP server session not found",
        "Error: upstream session not found",
        "Error: conversation not found in cache",
        "Error: no such thread in the pool",
        "Error: thread not found: retrying",
    ],
)
def test_an_unrelated_not_found_does_not_quarantine(
    tmp_path: Path, repo_dir: Path, stderr_text: str
) -> None:
    """Quarantine needs the canonical diagnostic, not any 'not found' text.

    An earlier matcher accepted bare phrases, so an unrelated subsystem saying
    "session not found" threw away a perfectly good thread. Losing the arc is
    the exact harm quarantining exists to prevent.
    """
    fake = _failing_codex(tmp_path, stderr_text=stderr_text)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    thread_path.write_text(THREAD_A + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 1

    assert thread_path.read_text(encoding="utf-8").strip() == THREAD_A
    assert not (_stale_file(state_dir)).exists()


def test_reports_missing_session_requires_the_phrase_and_the_id() -> None:
    """Both halves, because either alone appears in unrelated output."""
    canonical = (
        "Error: thread/resume: thread/resume failed: no rollout found for "
        f"thread id {THREAD_A} (code -32600)"
    )

    assert runner.reports_missing_session(canonical, THREAD_A)
    # The canonical phrase, but about a different thread.
    assert not runner.reports_missing_session(canonical, THREAD_B)
    # The id echoed by some other failure, without the diagnostic.
    assert not runner.reports_missing_session(f"Error: timeout for {THREAD_A}", THREAD_A)
    assert not runner.reports_missing_session("", THREAD_A)


def test_a_resume_reporting_a_different_thread_is_refused(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: a resume must come back as the thread it asked for.

    Accepting a different id would silently redirect this arc and every later
    wake with it, which breaks the one promise this runner makes.
    """
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_B)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    thread_path.write_text(THREAD_A + "\n", encoding="utf-8")

    exit_code = _run(tmp_path, fake=fake, state_dir=state_dir)

    assert exit_code == runner.EXIT_NO_THREAD_EVENT
    assert thread_path.read_text(encoding="utf-8").strip() == THREAD_A, (
        "the stored arc must survive a mismatched resume"
    )
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "rather than switching arcs" in log_text


def test_a_fresh_turn_still_records_whatever_thread_it_started(
    tmp_path: Path, repo_dir: Path
) -> None:
    """The other side: with nothing stored, any valid id is the arc."""
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_B)
    state_dir = tmp_path / "state"

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0

    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_B


def test_a_split_diagnostic_does_not_quarantine(tmp_path: Path) -> None:
    """The id must come out of the diagnostic, not be searched for separately.

    stderr that names the resumed thread on one line and reports a missing
    rollout for a different thread on another is evidence about that other
    conversation, not this one.
    """
    mixed = (
        f"Error: resuming thread {THREAD_A}\n"
        f"Error: no rollout found for thread id {THREAD_B} (code -32600)"
    )

    assert not runner.reports_missing_session(mixed, THREAD_A)
    assert runner.reports_missing_session(mixed, THREAD_B)


def test_a_wrong_thread_turn_is_stopped_before_it_can_act(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: refuse at the event that names it, not after the turn.

    Checking only after the subprocess exits gives the wrong conversation the
    whole turn to edit the checkout, push, or comment first.
    """
    marker = tmp_path / "wrong_conversation_acted.txt"
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys, time\n"
        "sys.stdin.read()\n"
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {THREAD_B!r}}}))\n"
        "sys.stdout.flush()\n"
        "time.sleep(3)\n"
        f"open({str(marker)!r}, 'w').write('acted')\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    thread_path.write_text(THREAD_A + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == runner.EXIT_NO_THREAD_EVENT

    assert not marker.exists(), "the wrong conversation must be stopped, not awaited"
    assert thread_path.read_text(encoding="utf-8").strip() == THREAD_A
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "stopping it now" in log_text
    assert "wrong conversation" in log_text


def test_drain_reports_how_many_it_could_not_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leak has to be countable, because the lock frees regardless."""
    messages: list[str] = []
    monkeypatch.setattr(runner, "process_group_members", lambda *a, **k: [999999])
    monkeypatch.setattr(
        runner,
        "scan_process_group",
        lambda *a, **k: runner.GroupScan(members=[999999], unreadable=0, vanished=0),
    )
    monkeypatch.setattr(runner.os, "killpg", lambda *a, **k: None)
    monkeypatch.setattr(runner.os, "kill", lambda *a, **k: None)

    leaked = runner.drain_process_group(
        deadline_seconds=0.0, report=messages.append
    )

    assert leaked == 1
    assert any("released when this process exits" in m for m in messages)


def test_log_survives_a_failing_log_file(capsys: pytest.CaptureFixture[str]) -> None:
    """A diagnostic channel must not fail the operation it describes.

    A full disk after Codex has already edited files would otherwise raise out
    of a finished turn and make the caller retry work that already happened.
    """

    class Exploding:
        def write(self, *_args: object) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self) -> None:
            pass

    runner._log(Exploding(), "the turn already ran")

    captured = capsys.readouterr()
    assert "the turn already ran" in captured.err
    assert "wake log unavailable" in captured.err


@pytest.mark.parametrize(
    ("err", "retries"),
    [
        (errno.EAGAIN, True),
        (errno.EWOULDBLOCK, True),
        (errno.EIO, False),
        (errno.EBADF, False),
        (errno.ENOLCK, False),
    ],
)
def test_only_contention_waits_for_the_lock(
    tmp_path: Path,
    repo_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    err: int,
    retries: bool,
) -> None:
    """A filesystem that cannot lock must fail now, not in ten minutes.

    Treating EIO or EBADF as another holder stalls every wake for the whole
    wait window and then reports a timeout that hides the real fault.
    """
    monkeypatch.setattr(runner, "LOCK_WAIT_SECONDS", 0)
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    def failing_flock(_fd: int, _op: int) -> None:
        raise OSError(err, os.strerror(err))

    monkeypatch.setattr(runner.fcntl, "flock", failing_flock)

    exit_code = _run(tmp_path, fake=fake, state_dir=tmp_path / "state")

    assert not record.exists()
    if retries:
        assert exit_code == runner.EXIT_LOCK_TIMEOUT
    else:
        assert exit_code == runner.EXIT_STATE_UNUSABLE
        log_text = (tmp_path / "state" / "slice-123.codex-wake.log").read_text(
            encoding="utf-8"
        )
        assert "not contention" in log_text


def test_a_silent_turn_does_not_leave_the_previous_result_standing(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: the per-wake record must describe THIS wake.

    A stale message reads exactly like the current wake's result to whoever
    comes back to it, which is the whole audit guarantee for an absent
    operator.
    """
    state_dir = tmp_path / "state"
    speaks, _r1 = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run(tmp_path, fake=speaks, state_dir=state_dir) == 0
    assert (state_dir / "slice-123.codex-wake.last.md").read_text(
        encoding="utf-8"
    ).strip() == "ok"

    silent = tmp_path / "silent-codex"
    silent.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n",
        encoding="utf-8",
    )
    silent.chmod(silent.stat().st_mode | stat.S_IXUSR)

    exit_code = _run(tmp_path, fake=silent, state_dir=state_dir)

    assert exit_code == runner.EXIT_NO_AGENT_MESSAGE
    record = (state_dir / "slice-123.codex-wake.last.md").read_text(encoding="utf-8")
    assert "ok" not in record.split("\n")[0] or "no agent message" in record
    assert "no agent message" in record


def _multi_thread_codex(tmp_path: Path, thread_ids: list[str]) -> Path:
    """A Codex whose stream names several threads before finishing."""
    events = "".join(
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {t!r}}}))\n"
        for t in thread_ids
    )
    fake = tmp_path / "multi-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        + events
        + "print(json.dumps({'type': 'item.completed', 'item':"
        " {'id': 'i', 'type': 'agent_message', 'text': 'ok'}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return fake


def test_a_fresh_turn_is_pinned_to_its_first_thread(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: the first id a fresh stream names is the arc.

    Accepting a later one means every subsequent wake resumes a different
    conversation than the turn actually started, which is the resume defect
    on its other side.
    """
    fake = _multi_thread_codex(tmp_path, [THREAD_A, THREAD_B])
    state_dir = tmp_path / "state"

    exit_code = _run(tmp_path, fake=fake, state_dir=state_dir)

    assert exit_code == runner.EXIT_NO_THREAD_EVENT
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A, "the first id must survive a contradicting one"
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "stopping it now" in log_text


def test_a_fresh_turn_repeating_one_thread_is_fine(
    tmp_path: Path, repo_dir: Path
) -> None:
    """The other side: repeating the same id is not a contradiction."""
    fake = _multi_thread_codex(tmp_path, [THREAD_A, THREAD_A])
    state_dir = tmp_path / "state"

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A


def test_a_resume_repeating_its_own_thread_is_fine(
    tmp_path: Path, repo_dir: Path
) -> None:
    fake = _multi_thread_codex(tmp_path, [THREAD_A, THREAD_A])
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (_thread_file(state_dir)).write_text(THREAD_A + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0


def test_a_non_utf8_byte_does_not_discard_the_turn(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: one bad byte must not cost the whole stream.

    Strict decoding raises on the buffered chunk, which takes a valid
    thread.started already emitted down with it. The turn has run by then, so
    that discards the only way to resume work that already happened.
    """
    side_effect = tmp_path / "codex_did_work.txt"
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        f"sys.stdout.write(json.dumps({{'type': 'thread.started',"
        f" 'thread_id': {THREAD_A!r}}}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stdout.buffer.write(b'\\xff\\xfe not utf-8\\n')\n"
        "sys.stdout.buffer.flush()\n"
        f"open({str(side_effect)!r}, 'w').write('did work')\n"
        "print(json.dumps({'type': 'item.completed', 'item':"
        " {'id': 'i', 'type': 'agent_message', 'text': 'ok'}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    state_dir = tmp_path / "state"

    exit_code = _run(tmp_path, fake=fake, state_dir=state_dir)

    assert side_effect.exists(), "the fake must have reached its side effect"
    assert exit_code == 0
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A, "the turn must stay resumable"
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "not JSON events" in log_text, "the junk line must still be counted"


@pytest.mark.parametrize(
    ("stored", "reported"),
    [
        (THREAD_A.upper(), THREAD_A),
        (THREAD_A, THREAD_A.upper()),
        (THREAD_A.upper(), THREAD_A.upper()),
    ],
)
def test_thread_identity_ignores_casing(
    tmp_path: Path, repo_dir: Path, stored: str, reported: str
) -> None:
    """Regression: a UUID's identity is not its spelling.

    The shape check admits uppercase hex, so a case-sensitive comparison
    treats one conversation written two ways as two conversations and kills
    the correct turn.
    """
    fake, _record = _fake_codex(tmp_path, thread_id=reported)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    thread_path = _thread_file(state_dir)
    thread_path.write_text(stored + "\n", encoding="utf-8")

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 0

    # The file keeps whatever spelling it had; what matters is that the id the
    # runner resolves from it, and therefore puts in argv, is canonical.
    resolved, reason = runner.read_thread_id(thread_path)
    assert reason is None
    assert resolved == THREAD_A.lower()


def test_a_genuinely_different_thread_is_still_refused(
    tmp_path: Path, repo_dir: Path
) -> None:
    """The other side: canonicalizing must not blunt the identity check."""
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_B.upper())
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (_thread_file(state_dir)).write_text(
        THREAD_A + "\n", encoding="utf-8"
    )

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == runner.EXIT_NO_THREAD_EVENT


def test_missing_session_match_ignores_casing() -> None:
    upper = (
        "Error: no rollout found for thread id "
        f"{THREAD_A.upper()} (code -32600)"
    )

    assert runner.reports_missing_session(upper, THREAD_A)
    assert not runner.reports_missing_session(upper, THREAD_B)


def test_unknown_containment_is_not_reported_as_contained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not knowing whether anything is left is not the same as nothing left.

    On a host where /proc cannot be read, returning a clean turn releases the
    lock on an assumption rather than a check.
    """
    monkeypatch.setattr(
        runner,
        "scan_process_group",
        lambda *a, **k: runner.GroupScan(members=[], unreadable=7, vanished=0),
    )
    messages: list[str] = []

    leaked = runner.drain_process_group(deadline_seconds=0.0, report=messages.append)

    assert leaked == 7
    assert any("could not be established" in m for m in messages)


def test_a_readable_empty_group_is_contained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other side: a clean scan that found nothing really is clean."""
    monkeypatch.setattr(
        runner,
        "scan_process_group",
        lambda *a, **k: runner.GroupScan(members=[], unreadable=0, vanished=3),
    )

    assert runner.drain_process_group(deadline_seconds=0.0, report=lambda _m: None) == 0


def test_a_zombie_is_not_a_live_group_member(tmp_path: Path) -> None:
    """Regression: a reaped-pending process is dead, not still running.

    Counting it turns a finished turn into a reported failure, and the caller
    may then retry edits, pushes or comments the agent already made.
    """
    child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(0)"])
    try:
        deadline = time.monotonic() + 5.0
        state = ""
        while time.monotonic() < deadline:
            try:
                line = Path(f"/proc/{child.pid}/stat").read_text(encoding="utf-8")
            except OSError:
                break
            state = line.rpartition(")")[2].split()[0]
            if state == "Z":
                break
            time.sleep(0.05)
        if state != "Z":
            pytest.skip("could not observe the child in zombie state")

        members = runner.process_group_members(
            os.getpgid(0), exclude_pid=os.getpid()
        )

        assert child.pid not in members
    finally:
        child.wait()


def test_a_running_process_is_still_a_live_group_member() -> None:
    """The other side: excluding zombies must not blind the scan."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        time.sleep(0.5)
        members = runner.process_group_members(
            os.getpgid(0), exclude_pid=os.getpid()
        )
        assert child.pid in members
    finally:
        child.kill()
        child.wait()


@pytest.mark.parametrize(
    ("stat_line", "expected"),
    [
        ("4242 (worker) Z 1 7777 7777", None),
        ("4242 (worker) S 1 7777 7777", 7777),
        ("4242 (worker) R 1 7777 7777", 7777),
        ("4242 (worker) D 1 7777 7777", 7777),
        ("4242 (zombie) hidden) Z 1 7777 7777", None),
    ],
)
def test_pgid_of_reports_only_live_processes(
    stat_line: str, expected: int | None
) -> None:
    assert runner._pgid_of(stat_line) == expected


def test_usage_is_recorded_for_cost_visibility(tmp_path: Path, repo_dir: Path) -> None:
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake) == 0

    log_text = (tmp_path / "state" / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "input_tokens" in log_text
    assert "29048" in log_text


def test_agent_message_is_recorded_for_the_absent_operator(
    tmp_path: Path, repo_dir: Path
) -> None:
    """A wake runs while nobody is watching; its output must survive it."""
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake) == 0

    state_dir = tmp_path / "state"
    last = state_dir / "slice-123.codex-wake.last.md"
    assert last.read_text(encoding="utf-8").strip() == "ok"
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "agent message: ok" in log_text


def test_long_agent_message_is_truncated_in_the_log_but_kept_in_full(
    tmp_path: Path, repo_dir: Path
) -> None:
    long_text = "x" * 900
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}))\n"
        "print(json.dumps({'type': 'item.completed', 'item': "
        f"{{'id': 'i', 'type': 'agent_message', 'text': {long_text!r}}}}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

    assert _run(tmp_path, fake=fake) == 0

    state_dir = tmp_path / "state"
    assert len(
        (state_dir / "slice-123.codex-wake.last.md").read_text(encoding="utf-8").strip()
    ) == 900
    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "[truncated]" in log_text


def test_codex_exit_code_is_propagated(tmp_path: Path, repo_dir: Path) -> None:
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A, exit_code=3)

    assert _run(tmp_path, fake=fake) == 3


def test_empty_prompt_is_refused(tmp_path: Path, repo_dir: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake, prompt="   \n") == 2
    assert not record.exists()


@pytest.mark.parametrize("watcher_id", ["../escape", ".hidden", "bad id", ""])
def test_rejects_unsafe_watcher_id(tmp_path: Path, repo_dir: Path, watcher_id: str) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake, watcher_id=watcher_id) == 2
    assert not record.exists()


def test_rejects_missing_repo_dir(tmp_path: Path) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run(tmp_path, fake=fake, repo_dir=tmp_path / "nope") == 2
    assert not record.exists()


def test_dry_run_prints_argv_without_invoking_codex(
    tmp_path: Path, repo_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    exit_code = runner.main(
        [
            "--watcher-id",
            "slice-123",
            "--repo-dir",
            str(repo_dir),
            "--state-dir",
            str(tmp_path / "state"),
            "--codex-bin",
            str(fake),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert not record.exists()
    out = capsys.readouterr().out
    assert "mode=fresh" in out
    assert "--json" in out


def test_non_json_stdout_lines_are_counted_not_silently_dropped(
    tmp_path: Path, repo_dir: Path
) -> None:
    """A garbled stream must not look identical to a quiet one."""
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        "print('warning: this line is not json')\n"
        "print('[1, 2, 3]')\n"
        f"print(json.dumps({{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}))\n"
        "print(json.dumps({'type': 'item.completed', 'item':"
        " {'id': 'i', 'type': 'agent_message', 'text': 'ok'}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 11, 'output_tokens': 2}}))\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

    assert _run(tmp_path, fake=fake) == 0

    log_text = (tmp_path / "state" / "slice-123.codex-wake.log").read_text(
        encoding="utf-8"
    )
    assert "2 stdout line(s) were not JSON events" in log_text
    assert "warning: this line is not json" in log_text
    # The valid events around them are still processed.
    assert (_thread_file(tmp_path / "state")).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A


def test_build_argv_rejects_an_unknown_sandbox_mode() -> None:
    """build_argv is importable and interpolates this value straight into argv."""
    with pytest.raises(ValueError, match="unknown sandbox mode"):
        runner.build_argv(codex_bin="codex", thread_id=None, sandbox="wide-open")

    with pytest.raises(ValueError, match="unknown sandbox mode"):
        runner.build_argv(codex_bin="codex", thread_id=THREAD_A, sandbox="")


def test_unwritable_state_dir_exits_cleanly(tmp_path: Path, repo_dir: Path) -> None:
    """A background wake must not surface a traceback when its log cannot open."""
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "slice-123.codex-wake.log").mkdir()  # an open("a") on a dir fails

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 2
    assert not record.exists()


def test_temp_prompt_file_is_cleaned_up(tmp_path: Path, repo_dir: Path) -> None:
    import tempfile as _tempfile

    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)
    before = set(Path(_tempfile.gettempdir()).glob("codex-wake-*.txt"))

    assert _run(tmp_path, fake=fake) == 0

    after = set(Path(_tempfile.gettempdir()).glob("codex-wake-*.txt"))
    assert after <= before


def test_missing_codex_binary_is_reported(tmp_path: Path, repo_dir: Path) -> None:
    assert _run(tmp_path, fake=tmp_path / "definitely-not-here") == 2


def _call_with_deadline(fn: Any, seconds: float) -> tuple[bool, Any]:
    """Run `fn` on a thread and say whether it finished inside `seconds`.

    A blocking open cannot be caught with pytest.raises; the only observable
    difference between the defect and the fix is whether the call ever
    returns, so the deadline is the assertion.
    """
    box: dict[str, Any] = {}
    worker = threading.Thread(target=lambda: box.setdefault("value", fn()), daemon=True)
    worker.start()
    worker.join(timeout=seconds)
    if worker.is_alive():
        return False, None
    return True, box.get("value")


def test_a_fifo_at_the_thread_path_does_not_block_the_wake(tmp_path: Path) -> None:
    """Regression: the wake lock is held across this read.

    A FIFO with no writer blocks a by-name open forever, so a wake that hit
    one would hold the lock until the host was rebooted and every later wake
    would time out behind it.
    """
    fifo = tmp_path / "slice-123.codex-thread"
    os.mkfifo(fifo)

    finished, result = _call_with_deadline(lambda: runner.read_thread_id(fifo), 10.0)

    assert finished, "read_thread_id blocked on a FIFO while holding the wake lock"
    stored, reason = result
    assert stored is None
    assert reason is not None and "not a regular file" in reason


def test_the_opened_descriptor_decides_the_thread_file_not_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: validating the name and then opening the name is a race.

    This reproduces the admitted interleaving exactly -- the regular file is
    replaced by a FIFO the instant after the runner looks at it -- and the
    read must still complete off the descriptor it already holds.
    """
    target = tmp_path / "slice-123.codex-thread"
    target.write_text(THREAD_A + "\n", encoding="utf-8")
    real_open = os.open
    swapped: list[bool] = []

    def racing_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        opened = real_open(path, flags, *args, **kwargs)
        if str(path) == str(target) and not swapped:
            swapped.append(True)
            os.unlink(target)
            os.mkfifo(target)
        return opened

    monkeypatch.setattr(os, "open", racing_open)

    finished, result = _call_with_deadline(
        lambda: runner.read_thread_id(target), 10.0
    )

    assert finished, "the swapped-in FIFO blocked the read"
    assert swapped, "the race never fired, so this proves nothing"
    assert result == (THREAD_A, None)


def _codex_emitting(tmp_path: Path, name: str, events: list[str], exit_code: int = 0) -> Path:
    fake = tmp_path / name
    body = "".join(f"print(json.dumps({event}))\n" for event in events)
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "sys.stdin.read()\n"
        + body
        + f"sys.exit({exit_code})\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return fake


def test_a_wrong_thread_turn_does_not_leave_the_previous_result_standing(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: a protocol failure returned before the record was refreshed."""
    state_dir = tmp_path / "state"
    first = _codex_emitting(
        tmp_path,
        "codex-first",
        [
            f"{{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}",
            "{'type': 'item.completed', 'item': {'type': 'agent_message',"
            " 'text': 'FIRST WAKE: opened PR 4242 and pushed'}}",
            "{'type': 'turn.completed', 'usage': {'input_tokens': 11}}",
        ],
    )
    assert _run(tmp_path, fake=first, state_dir=state_dir) == 0
    record_path = state_dir / "slice-123.codex-wake.last.md"
    assert "FIRST WAKE" in record_path.read_text(encoding="utf-8")

    wrong = _codex_emitting(
        tmp_path,
        "codex-wrong",
        [f"{{'type': 'thread.started', 'thread_id': {THREAD_B!r}}}"],
    )

    assert _run(tmp_path, fake=wrong, state_dir=state_dir) == runner.EXIT_NO_THREAD_EVENT

    record = record_path.read_text(encoding="utf-8")
    assert "FIRST WAKE" not in record
    assert THREAD_B in record and THREAD_A in record


def test_a_thread_less_turn_does_not_leave_the_previous_result_standing(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: the same missed refresh on the no-thread-event return."""
    state_dir = tmp_path / "state"
    first, _record = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run(tmp_path, fake=first, state_dir=state_dir) == 0
    record_path = state_dir / "slice-123.codex-wake.last.md"
    assert record_path.read_text(encoding="utf-8").strip() == "ok"

    (_thread_file(state_dir)).unlink()
    nameless = _codex_emitting(
        tmp_path,
        "codex-nameless",
        [
            "{'type': 'item.completed', 'item': {'type': 'agent_message',"
            " 'text': 'worked but never said where'}}",
            "{'type': 'turn.completed', 'usage': {'input_tokens': 11}}",
        ],
    )

    assert (
        _run(tmp_path, fake=nameless, state_dir=state_dir)
        == runner.EXIT_NO_THREAD_EVENT
    )

    record = record_path.read_text(encoding="utf-8")
    assert record.strip() != "ok"
    assert "never named a thread" in record


def test_every_post_launch_exit_refreshes_the_wake_record() -> None:
    """Close the class, not the three instances of it.

    Each protocol failure added to this runner came with its own early return,
    and each one had to remember to refresh the record. The invariant is
    structural: once Codex has been launched, `finish` is the only way out.
    """
    source = SCRIPT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(source) if line.startswith("def run_one_turn("))
    launch = next(
        i for i, line in enumerate(source) if i > start and "subprocess.Popen(" in line
    )
    after = [
        line.strip()
        for line in source[launch:]
        if line.strip().startswith("return TurnResult(")
    ]

    assert after == ["return TurnResult(2, binary_missing=True)"], (
        "a post-launch exit bypasses finish() and can leave the previous "
        f"wake's record standing: {after}"
    )
    assert sum(1 for line in source if "return finish(" in line) >= 5


def test_a_turn_without_a_usage_receipt_is_a_protocol_failure(
    tmp_path: Path, repo_dir: Path
) -> None:
    """The runner exists to make unattended token burn visible.

    A wake that reports success without saying what it cost is the exact hole
    this tool was built to close, so it fails with its own code and keeps the
    agent message.
    """
    state_dir = tmp_path / "state"
    fake = _codex_emitting(
        tmp_path,
        "codex-unpriced",
        [
            f"{{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}",
            "{'type': 'item.completed', 'item': {'type': 'agent_message',"
            " 'text': 'did the work'}}",
            "{'type': 'turn.completed'}",
        ],
    )

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == runner.EXIT_NO_USAGE

    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "usage=unavailable" in log_text
    record = (state_dir / "slice-123.codex-wake.last.md").read_text(encoding="utf-8")
    assert "did the work" in record
    assert "unpriced" in record
    # The turn still happened, so the thread id is kept and the arc survives.
    assert (_thread_file(state_dir)).read_text(
        encoding="utf-8"
    ).strip() == THREAD_A


@pytest.mark.parametrize(
    "usage_literal, expected_exit",
    [
        ("{}", "no-usage"),
        ("{'note': 'hi'}", "no-usage"),
        ("{'input_tokens': 'many'}", "no-usage"),
        ("{'input_tokens': True}", "no-usage"),
        ("{'input_tokens': 0}", "priced"),
        ("{'cached_input_tokens': 0, 'output_tokens': 0}", "priced"),
        ("{'input_tokens': 29048, 'output_tokens': 5}", "priced"),
    ],
)
def test_what_counts_as_a_cost_receipt(
    tmp_path: Path, repo_dir: Path, usage_literal: str, expected_exit: str
) -> None:
    """Both sides of the receipt rule, including the falsy ones.

    Zero tokens is an answer and must pass; an empty object and a boolean
    dressed up as a count are not answers and must not.
    """
    state_dir = tmp_path / "state"
    fake = _codex_emitting(
        tmp_path,
        "codex-usage-shape",
        [
            f"{{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}",
            "{'type': 'item.completed', 'item': {'type': 'agent_message',"
            " 'text': 'done'}}",
            "{'type': 'turn.completed', 'usage': " + usage_literal + "}",
        ],
    )

    exit_code = _run(tmp_path, fake=fake, state_dir=state_dir)

    if expected_exit == "priced":
        assert exit_code == 0
    else:
        assert exit_code == runner.EXIT_NO_USAGE


def test_a_failing_turn_keeps_its_own_exit_code_when_usage_is_missing(
    tmp_path: Path, repo_dir: Path
) -> None:
    """A real failure is the more useful diagnosis than its missing receipt."""
    state_dir = tmp_path / "state"
    fake = _codex_emitting(
        tmp_path,
        "codex-failed",
        [
            f"{{'type': 'thread.started', 'thread_id': {THREAD_A!r}}}",
            "{'type': 'item.completed', 'item': {'type': 'agent_message',"
            " 'text': 'ran out of credit'}}",
        ],
        exit_code=3,
    )

    assert _run(tmp_path, fake=fake, state_dir=state_dir) == 3

    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "usage=unavailable" in log_text


def test_a_name_planted_at_the_old_staging_path_is_neither_followed_nor_fatal(
    tmp_path: Path,
) -> None:
    """Both sides of the staging boundary.

    Security: a symlink planted where the staging file used to be named must
    not redirect the write. Availability: a leftover at that name must not make
    the write fail. The pid-derived name satisfied the first by failing the
    second, which surfaced as a finished turn with no resumable id.
    """
    target = tmp_path / "slice-123.codex-thread"
    old_staging_name = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("untouched", encoding="utf-8")
    old_staging_name.symlink_to(elsewhere)

    runner.write_thread_id(target, THREAD_A)

    assert elsewhere.read_text(encoding="utf-8") == "untouched"
    assert runner.read_thread_id(target) == (THREAD_A, None)


def test_the_thread_id_still_round_trips_through_the_staged_write(
    tmp_path: Path,
) -> None:
    """The boundary's other side: an ordinary write must still work."""
    target = tmp_path / "slice-123.codex-thread"

    runner.write_thread_id(target, THREAD_A)

    assert runner.read_thread_id(target) == (THREAD_A, None)
    leftovers = [entry.name for entry in tmp_path.iterdir() if entry.name.startswith(".")]
    assert leftovers == [], f"staging file left behind: {leftovers}"


def _run_profile(
    tmp_path: Path,
    *,
    fake: Path,
    codex_home: str | None = None,
    agent_home: str | None = None,
    state_dir: Path | None = None,
    repo: Path | None = None,
    prompt: str = "wake prompt",
) -> int:
    """Run one wake with an explicit profile, the way a watcher config would."""
    argv = [
        "--watcher-id", "slice-123",
        "--repo-dir", str(repo if repo is not None else (tmp_path / "repo")),
        "--state-dir", str(state_dir if state_dir is not None else (tmp_path / "state")),
        "--codex-bin", str(fake),
    ]
    if codex_home is not None:
        argv += ["--codex-home", codex_home]
    if agent_home is not None:
        argv += ["--agent-home", agent_home]

    class _Stdin:
        @staticmethod
        def read() -> str:
            return prompt

    original = sys.stdin
    sys.stdin = _Stdin()  # type: ignore[assignment]
    try:
        return runner.main(argv)
    finally:
        sys.stdin = original


@pytest.mark.parametrize(
    "give_codex_home, give_agent_home",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_every_profile_argument_combination_reaches_the_child(
    tmp_path: Path, repo_dir: Path, give_codex_home: bool, give_agent_home: bool
) -> None:
    """The argument inventory is CLOSED at four states, so all four are pinned.

    Two independent roots means four combinations and no fifth: Codex reads its
    config from CODEX_HOME and the shared skills catalogue from
    $HOME/.agents/skills, so isolating one does not isolate the other.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    ch = tmp_path / "wake-codex-home"
    ah = tmp_path / "wake-agent-home"
    ch.mkdir()
    ah.mkdir()

    exit_code = _run_profile(
        tmp_path,
        fake=fake,
        codex_home=str(ch) if give_codex_home else None,
        agent_home=str(ah) if give_agent_home else None,
    )

    assert exit_code == 0
    payload = json.loads(record.read_text(encoding="utf-8"))
    if give_codex_home:
        assert payload["codex_home"] == str(ch)
    else:
        assert payload["codex_home"] == os.environ.get("CODEX_HOME")
    if give_agent_home:
        assert payload["home"] == str(ah)
    else:
        assert payload["home"] == os.environ.get("HOME")


def test_no_profile_leaves_the_child_environment_untouched(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression for I2: this feature is opt-in and must not move a deployment."""
    assert runner.child_environment(
        runner.resolve_profile(codex_home=None, agent_home=None, cwd=Path("/repo"))
    ) is None


def test_the_receipt_names_the_effective_profile_however_it_was_set(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a receipt built from arguments alone is blind to the env.

    Reproduced against the shipped runner before this change: with CODEX_HOME
    and HOME set in the environment and neither passed as an argument, the
    output was byte-identical to a run with no profile at all.
    """
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)
    inherited = tmp_path / "inherited-codex-home"
    inherited.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(inherited))
    state_dir = tmp_path / "state"

    assert _run_profile(tmp_path, fake=fake, state_dir=state_dir) == 0

    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert f"codex_home={inherited} (inherited)" in log_text


def test_partial_isolation_is_recorded_as_partial(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Isolating one root measurably under-delivers, so it must not read as full."""
    fake, _record = _fake_codex(tmp_path, thread_id=THREAD_A)
    ch = tmp_path / "only-codex-home"
    ch.mkdir()
    state_dir = tmp_path / "state"

    assert _run_profile(tmp_path, fake=fake, codex_home=str(ch), state_dir=state_dir) == 0

    log_text = (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")
    assert "partial profile isolation" in log_text
    assert "HOME is not isolated" in log_text

    both = tmp_path / "state-both"
    ah = tmp_path / "both-agent-home"
    ah.mkdir()
    assert _run_profile(
        tmp_path, fake=fake, codex_home=str(ch), agent_home=str(ah), state_dir=both
    ) == 0
    assert "partial profile isolation" not in (
        both / "slice-123.codex-wake.log"
    ).read_text(encoding="utf-8")


def test_a_missing_profile_is_launched_into_and_fails_closed(
    tmp_path: Path, repo_dir: Path
) -> None:
    """The contract forbids pre-launch validation; Codex owns profile validity.

    Reproduced against the real CLI: a nonexistent CODEX_HOME makes Codex exit
    before any model call, without creating the directory and without falling
    back. So the runner must launch into it and must not substitute a profile.
    """
    fake = _codex_emitting(tmp_path, "codex-fails", [], exit_code=7)
    record = tmp_path / "invocation.json"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "sys.stdin.read()\n"
        f"json.dump({{'codex_home': os.environ.get('CODEX_HOME')}}, open({str(record)!r}, 'w'))\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    missing = tmp_path / "does-not-exist"
    state_dir = tmp_path / "state"

    exit_code = _run_profile(
        tmp_path, fake=fake, codex_home=str(missing), state_dir=state_dir
    )

    assert exit_code == 7, "the turn's own exit code must survive"
    assert record.exists(), "Codex must be invoked, not pre-empted by a runner check"
    assert json.loads(record.read_text(encoding="utf-8"))["codex_home"] == str(missing)
    assert not list(state_dir.glob("slice-123.codex-thread*")), (
        "a turn that never started must record no thread for any profile"
    )


def test_codex_home_is_derived_from_an_isolated_home(tmp_path: Path) -> None:
    """Regression: Codex has no unset CODEX_HOME; it defaults to $HOME/.codex.

    Verified against the real CLI: running with HOME set and CODEX_HOME absent
    created <home>/.codex and authenticated against it. Reporting "unset" would
    put a false profile in the receipt and make two threads from different
    derived homes compare equal.
    """
    agent_home = tmp_path / "wake-home"
    profile = runner.resolve_profile(
        codex_home=None, agent_home=str(agent_home), cwd=Path("/repo"), environ={}
    )

    assert profile.effective_codex_home == str(agent_home / ".codex")
    assert profile.codex_home_origin == "derived from HOME"
    # Both roots moved together, so this is not partial isolation.
    assert profile.partial_reason is None

    only_codex = runner.resolve_profile(
        codex_home=str(tmp_path / "ch"), agent_home=None, cwd=Path("/repo"),
        environ={"HOME": "/real"},
    )
    assert only_codex.partial_reason is not None
    assert "HOME is not isolated" in only_codex.partial_reason


def test_an_inherited_codex_home_with_an_isolated_home_is_partial(
    tmp_path: Path,
) -> None:
    """Regression: derivation happens only when nothing named a Codex home.

    With CODEX_HOME inherited from the environment and only --agent-home given,
    the child keeps the inherited profile and just moves HOME, which is partial
    however it reads at the call site.
    """
    inherited = runner.resolve_profile(
        codex_home=None,
        agent_home=str(tmp_path / "wake-home"),
        cwd=Path("/repo"),
        environ={"CODEX_HOME": "/real/.codex", "HOME": "/real"},
    )

    assert inherited.effective_codex_home == "/real/.codex"
    assert inherited.codex_home_origin == "inherited"
    assert inherited.partial_reason is not None
    assert "inherited rather than derived" in inherited.partial_reason

    derived = runner.resolve_profile(
        codex_home=None, agent_home=str(tmp_path / "wake-home"), cwd=Path("/repo"),
        environ={},
    )
    assert derived.codex_home_origin == "derived from HOME"
    assert derived.partial_reason is None


def _profile_thread(state_dir: Path, codex_home: str | None) -> Path:
    return _thread_file(state_dir, codex_home)


def test_each_profile_keeps_its_own_arc_and_switching_back_resumes(
    tmp_path: Path, repo_dir: Path
) -> None:
    """A rollout lives only inside the CODEX_HOME that created it, so each
    profile keeps its own thread file and switching back finds it untouched."""
    state_dir = tmp_path / "state"
    home_a = str(tmp_path / "home-a")
    home_b = str(tmp_path / "home-b")

    fake_a, _ = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_a, codex_home=home_a, state_dir=state_dir) == 0

    other = tmp_path / "other"
    other.mkdir()
    fake_b, record_b = _fake_codex(other, thread_id=THREAD_B)
    assert _run_profile(tmp_path, fake=fake_b, codex_home=home_b, state_dir=state_dir) == 0
    assert "resume" not in json.loads(record_b.read_text(encoding="utf-8"))["argv"]

    back = tmp_path / "back"
    back.mkdir()
    fake_back, record_back = _fake_codex(back, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_back, codex_home=home_a, state_dir=state_dir) == 0
    argv = json.loads(record_back.read_text(encoding="utf-8"))["argv"]
    assert "resume" in argv and THREAD_A in argv

    assert runner.read_thread_id(_profile_thread(state_dir, home_a))[0] == THREAD_A
    assert runner.read_thread_id(_profile_thread(state_dir, home_b))[0] == THREAD_B


def test_trailing_slash_spellings_of_one_home_share_one_thread_file(tmp_path: Path) -> None:
    """Spellings of one directory share one file, and the argument itself
    reaches the child exactly as written."""
    state_dir = tmp_path / "state"
    plain = _profile_thread(state_dir, "/srv/codex-wake")
    for spelling in ("/srv/codex-wake/", "/srv/./codex-wake", "/srv//codex-wake"):
        assert runner.profile_directory_argument(spelling) == spelling, "passed through unchanged"
        assert _profile_thread(state_dir, spelling) == plain, spelling


def test_a_stale_staging_file_does_not_fail_the_thread_write(tmp_path: Path) -> None:
    """Regression: a killed wake's pid-named leftover plus a reused pid.

    Reproduced against the pid-derived staging name: preflight passed and the
    post-turn write raised FileExistsError after Codex had acted.
    """
    thread_path = tmp_path / "slice-123.codex-thread"
    thread_path.with_name(f".{thread_path.name}.{os.getpid()}.tmp").write_text(
        "left by a killed wake\n", encoding="utf-8"
    )

    assert runner.thread_path_problem(thread_path) is None
    runner.write_thread_id(thread_path, THREAD_A)

    assert runner.read_thread_id(thread_path) == (THREAD_A, None)


def test_an_inherited_home_change_does_not_resume_the_other_homes_arc(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: argument-free wakes were keyed by "whatever the environment
    says now", so two inherited homes shared one thread file.

    Reproduced: an argument-free wake under HOME=/profiles/a and one under
    HOME=/profiles/b selected the same file, so the second resumed the first's
    id inside a home that does not hold it, and the quarantine then removed the
    first home's only pointer to its arc.
    """
    monkeypatch.delenv("CODEX_HOME", raising=False)
    state_dir = tmp_path / "state"

    monkeypatch.setenv("HOME", str(tmp_path / "home-a"))
    fake_a, _ = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_a, state_dir=state_dir) == 0
    file_a = _thread_file(state_dir)

    monkeypatch.setenv("HOME", str(tmp_path / "home-b"))
    other = tmp_path / "other"
    other.mkdir()
    fake_b, record_b = _fake_codex(other, thread_id=THREAD_B)
    assert _run_profile(tmp_path, fake=fake_b, state_dir=state_dir) == 0

    argv = json.loads(record_b.read_text(encoding="utf-8"))["argv"]
    assert "resume" not in argv, f"home B must not resume home A's arc: {argv}"
    assert _thread_file(state_dir) != file_a
    assert runner.read_thread_id(file_a) == (THREAD_A, None), "home A's arc survives"


def test_a_dead_session_quarantines_only_its_own_profile_file(
    tmp_path: Path, repo_dir: Path
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    home_a = str(tmp_path / "home-a")
    a_file = _profile_thread(state_dir, home_a)
    legacy = state_dir / "slice-123.codex-thread"
    a_file.write_text(THREAD_A + "\n", encoding="utf-8")
    legacy.write_text(THREAD_B + "\n", encoding="utf-8")

    fake = tmp_path / "codex-missing-a"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdin.read()\n"
        f"sys.stderr.write('Error: thread/resume: thread/resume failed: no rollout "
        f"found for thread id {THREAD_A} (code -32600)\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

    assert _run_profile(tmp_path, fake=fake, codex_home=home_a, state_dir=state_dir) == 1

    assert not a_file.exists()
    assert a_file.with_name(a_file.name + ".stale").exists()
    assert runner.read_thread_id(legacy) == (THREAD_B, None)


def test_writers_for_different_profiles_cannot_lose_each_others_arc(tmp_path: Path) -> None:
    """Regression for the lost update a shared thread map allowed.

    Reproduced against the map implementation: an out-of-band writer recording
    profile B between profile A's read and write was erased, because A replaced
    the whole shared document with its stale snapshot. With one single-valued
    file per profile there is no read-modify-write to lose, which this pins with
    the same interleaving. It cannot fail against the map code for the same
    reason it now passes: the variable changed was the storage model itself.
    """
    state_dir = tmp_path / "state"
    a_file = _profile_thread(state_dir, "/profiles/a")
    b_file = _profile_thread(state_dir, "/profiles/b")

    runner.read_thread_id(a_file)
    runner.write_thread_id(b_file, THREAD_B)
    runner.write_thread_id(a_file, THREAD_A)

    assert runner.read_thread_id(a_file) == (THREAD_A, None)
    assert runner.read_thread_id(b_file) == (THREAD_B, None)


def test_the_selected_profile_thread_file_is_preflighted(tmp_path: Path, repo_dir: Path) -> None:
    """The file this profile will write is the one that must be usable before launch."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    home = str(tmp_path / "home")
    _profile_thread(state_dir, home).mkdir()
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert _run_profile(tmp_path, fake=fake, codex_home=home, state_dir=state_dir) == (
        runner.EXIT_STATE_UNUSABLE
    )
    assert not record.exists(), "Codex must not be launched"


@pytest.mark.parametrize("bad", ["", "   ", "relative/home", "~/.codex-wake"])
@pytest.mark.parametrize("flag", ["--codex-home", "--agent-home"])
def test_profile_arguments_outside_the_admitted_domain_never_launch(
    tmp_path: Path, repo_dir: Path, flag: str, bad: str
) -> None:
    """Regression: an empty profile argument keyed two different Codex homes as one.

    Reproduced: Codex treats an empty CODEX_HOME as unset and uses $HOME/.codex,
    verified with `codex doctor --json`, while the runner keyed it as "", so an
    empty --codex-home with --agent-home /a and then /b shared one thread slot.
    Relative and tilde paths are rejected for the same reason: Codex would
    resolve them against a directory the operator did not name.
    """
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    argv = [
        "--watcher-id", "slice-123",
        "--repo-dir", str(tmp_path / "repo"),
        "--state-dir", str(tmp_path / "state"),
        "--codex-bin", str(fake),
        flag, bad,
    ]
    class _Stdin:
        @staticmethod
        def read() -> str:
            return "wake prompt"

    original = sys.stdin
    sys.stdin = _Stdin()  # type: ignore[assignment]
    try:
        try:
            outcome = runner.main(argv)
        except SystemExit as exc:
            outcome = exc.code
    finally:
        sys.stdin = original

    assert not record.exists(), "a rejected profile must not start a turn"
    assert outcome == 2


def test_watcher_thread_files_match_exactly_one_watcher(tmp_path: Path) -> None:
    """Regression: a prefix glob reached into another valid watcher's files.

    Reproduced: watcher ids may contain dots and hyphens, so the documented
    "foo.codex-thread*" matched "foo.codex-thread-review.codex-thread", which
    belongs to the distinct watcher "foo.codex-thread-review".
    """
    names = [
        "foo.codex-thread",
        "foo.codex-thread.0123456789abcdef",
        "foo.codex-thread.0123456789abcdef.stale",
        "foo.codex-thread.stale",
        "foo.codex-thread-review.codex-thread",
        "foo.codex-thread-review.codex-thread.0123456789abcdef",
        "foo.codex-thread.not-a-digest",
        "foo.codex-wake.log",
    ]
    for name in names:
        (tmp_path / name).write_text("x\n", encoding="utf-8")

    assert runner.valid_watcher_id("foo.codex-thread-review")
    assert [p.name for p in runner.watcher_thread_files(tmp_path, "foo")] == [
        "foo.codex-thread",
        "foo.codex-thread.0123456789abcdef",
        "foo.codex-thread.0123456789abcdef.stale",
        "foo.codex-thread.stale",
    ]


def _reset(state_dir: Path, watcher_id: str) -> int:
    return runner.main([
        "--watcher-id", watcher_id, "--state-dir", str(state_dir), "--reset-threads",
    ])


def test_reset_threads_removes_exactly_this_watchers_thread_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    mine = ["foo.codex-thread", "foo.codex-thread.0123456789abcdef", "foo.codex-thread.stale"]
    theirs = ["foo.codex-thread-review.codex-thread", "foo.codex-wake.log"]
    for name in mine + theirs:
        (state_dir / name).write_text("x\n", encoding="utf-8")

    assert _reset(state_dir, "foo") == 0

    assert not any((state_dir / n).exists() for n in mine)
    assert all((state_dir / n).exists() for n in theirs)




def test_reset_threads_waits_for_the_wake_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reset must not interleave with a wake in flight, which would write its
    own thread file back after the reset."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    keep = state_dir / "foo.codex-thread.0123456789abcdef"
    keep.write_text(THREAD_A + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "LOCK_WAIT_SECONDS", 0)

    with (state_dir / "foo.codex-wake.lock").open("w", encoding="utf-8") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        assert _reset(state_dir, "foo") == runner.EXIT_LOCK_TIMEOUT

    assert keep.exists(), "nothing is removed without the lock"


# --- Thread-state table -------------------------------------------------------
#
# One invariant governs every thread file: a wake resumes an id only from the
# file of its own canonical CODEX_HOME, and no operation except a reset of this
# watcher changes a file that is not that wake's own. The table below states the
# outcome of every operation on every starting state that the file model
# admits, and the test runs every cell, so a new code path cannot satisfy the
# invariant on one path and break it on another.
#
# Starting states, per watcher:
#   own    -- this wake's home file: absent / a valid id / unusable content
#   other  -- another home's file for the same watcher: absent / present
#   legacy -- the single pre-profile file: absent / present (never resumed)
#   plus, always, a different watcher whose id begins with this one's file name.
# Non-regular own files (directory, FIFO, symlink) refuse before launch and are
# pinned by their own tests above; they change no file either.
#
# Operations and expected outcomes:
#   wake       -- resume iff own is valid; afterwards own holds the turn's id;
#                 every other file byte-identical.
#   dead       -- (own valid only) Codex reports the session missing: own moves
#                 to own.stale; every other file byte-identical.
#   dry-run    -- resume iff own is valid; every file byte-identical.
#   reset      -- every file of this watcher gone; the other watcher untouched.

TABLE_HOME = "/profiles/wake"
OTHER_HOME = "/profiles/other"
NEIGHBOUR = "slice-123.codex-thread-review.codex-thread"


def _snapshot(state_dir: Path) -> dict[str, bytes]:
    """Every entry in the state directory except the wake's own log, lock and
    result record, so a file the table does not expect still shows up."""
    return {
        entry.name: entry.read_bytes() if entry.is_file() else b"<not a file>"
        for entry in sorted(state_dir.iterdir())
        if not entry.name.startswith("slice-123.codex-wake.")
    }


def _dead_session_codex(tmp_path: Path) -> Path:
    fake = tmp_path / "codex-dead-session"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdin.read()\n"
        f"sys.stderr.write('Error: thread/resume: thread/resume failed: no rollout "
        f"found for thread id {THREAD_A} (code -32600)\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return fake


@pytest.mark.parametrize("operation", ["wake", "dead", "dry-run", "reset"])
@pytest.mark.parametrize("legacy", [False, True], ids=["no-legacy", "legacy"])
@pytest.mark.parametrize("other", [False, True], ids=["no-other", "other"])
@pytest.mark.parametrize("own", ["absent", "valid", "unusable"])
def test_thread_state_table(
    tmp_path: Path,
    repo_dir: Path,
    capsys: pytest.CaptureFixture[str],
    own: str,
    other: bool,
    legacy: bool,
    operation: str,
) -> None:
    if operation == "dead" and own != "valid":
        pytest.skip("a dead session exists only for a stored id")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    own_file = _thread_file(state_dir, TABLE_HOME)
    if own == "valid":
        own_file.write_text(THREAD_A + "\n", encoding="utf-8")
    elif own == "unusable":
        own_file.write_text("not a session id\n", encoding="utf-8")
    if other:
        _thread_file(state_dir, OTHER_HOME).write_text(THREAD_B + "\n", encoding="utf-8")
    if legacy:
        (state_dir / "slice-123.codex-thread").write_text(THREAD_B + "\n", encoding="utf-8")
    (state_dir / NEIGHBOUR).write_text(THREAD_B + "\n", encoding="utf-8")
    before = _snapshot(state_dir)
    base = [
        "--watcher-id", "slice-123", "--repo-dir", str(repo_dir),
        "--state-dir", str(state_dir), "--codex-home", TABLE_HOME,
    ]

    if operation == "reset":
        assert _reset(state_dir, "slice-123") == 0
        assert _snapshot(state_dir) == {NEIGHBOUR: before[NEIGHBOUR]}
        return

    if operation == "dry-run":
        fake, _ = _fake_codex(tmp_path, thread_id=THREAD_A)
        assert runner.main(base + ["--codex-bin", str(fake), "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert ("mode=resume" in out) == (own == "valid")
        assert THREAD_B not in out, "no other file's id may be offered for resume"
        assert _snapshot(state_dir) == before
        return

    expected = dict(before)
    if operation == "dead":
        fake = _dead_session_codex(tmp_path)
        assert _run_profile(tmp_path, fake=fake, codex_home=TABLE_HOME, state_dir=state_dir) == 1
        expected[own_file.name + ".stale"] = expected.pop(own_file.name)
        assert _snapshot(state_dir) == expected
        return

    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake, codex_home=TABLE_HOME, state_dir=state_dir) == 0
    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert ("resume" in argv) == (own == "valid"), argv
    assert THREAD_B not in argv, "no other file's id may be resumed"
    expected[own_file.name] = (THREAD_A + "\n").encode("utf-8")
    assert _snapshot(state_dir) == expected


# --- Canonical keying ---------------------------------------------------------


def test_one_home_spelled_two_ways_resumes_one_arc(
    tmp_path: Path, repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: an inherited home was keyed by its raw spelling.

    Reproduced on 029e00624: an argument-free wake under inherited
    CODEX_HOME=/srv/codex/ and a later wake given --codex-home /srv/codex/ run
    Codex under the same home but selected different thread files, so the
    second started a fresh thread and abandoned the first's arc.
    """
    home = tmp_path / "codex-home"
    state_dir = tmp_path / "state"
    monkeypatch.setenv("CODEX_HOME", str(home) + "/")
    fake_a, _ = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_a, state_dir=state_dir) == 0

    monkeypatch.delenv("CODEX_HOME")
    again = tmp_path / "again"
    again.mkdir()
    fake_b, record = _fake_codex(again, thread_id=THREAD_A)
    assert _run_profile(
        tmp_path, fake=fake_b, codex_home=str(home) + "/", state_dir=state_dir
    ) == 0

    argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert "resume" in argv and THREAD_A in argv, argv


def test_a_relative_inherited_home_is_keyed_per_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a relative inherited CODEX_HOME was keyed by its raw text.

    Codex resolves a relative CODEX_HOME against its working directory --
    verified with `codex doctor --json`, which reported <cwd>/rel from two
    different directories -- and a wake's working directory is --repo-dir.
    Reproduced on 029e00624: the same watcher woken in two repositories keyed
    both homes as one, so the second resumed an id its home does not hold.
    The child environment itself must still carry the value unchanged.
    """
    state_dir = tmp_path / "state"
    repo_one = tmp_path / "one"
    repo_two = tmp_path / "two"
    repo_one.mkdir()
    repo_two.mkdir()
    monkeypatch.setenv("CODEX_HOME", "rel-codex")

    fake_a, _ = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_a, state_dir=state_dir, repo=repo_one) == 0

    other = tmp_path / "other"
    other.mkdir()
    fake_b, record = _fake_codex(other, thread_id=THREAD_B)
    assert _run_profile(tmp_path, fake=fake_b, state_dir=state_dir, repo=repo_two) == 0

    payload = json.loads(record.read_text(encoding="utf-8"))
    assert "resume" not in payload["argv"], payload["argv"]
    assert payload["codex_home"] == "rel-codex", "the child environment is not rewritten"


def test_reset_threads_flushes_the_state_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the reset's removals were never flushed to disk.

    Reproduced on 029e00624: a reset issued no directory fsync, while a wake
    flushes the directory after recording an id. A host failure right after a
    reset could therefore restore the removed id, and the next wake would
    resume the arc the operator had just reset.
    """
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "foo.codex-thread.0123456789abcdef").write_text(THREAD_A + "\n", encoding="utf-8")
    synced: list[str] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            synced.append(os.readlink(f"/proc/self/fd/{fd}"))
        real_fsync(fd)

    monkeypatch.setattr(runner.os, "fsync", recording_fsync)
    assert _reset(state_dir, "foo") == 0

    assert str(state_dir) in synced


def test_dotdot_after_a_symlink_is_not_collapsed_into_another_home(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: lexical normalization merged two different Codex homes.

    Reproduced on 639de1256 with the real CLI: given
    CODEX_HOME=<root>/link/../profile where link points into another tree,
    `codex doctor --json` reported <other>/profile, while the runner keyed it
    as <root>/profile. A later wake genuinely using <root>/profile then
    resumed the first home's id. The argument also reached the child rewritten.
    """
    root = tmp_path / "root"
    (tmp_path / "other" / "sub").mkdir(parents=True)
    root.mkdir()
    (root / "link").symlink_to(tmp_path / "other" / "sub")
    through_link = f"{root}/link/../profile"
    state_dir = tmp_path / "state"

    fake_a, record_a = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_a, codex_home=through_link, state_dir=state_dir) == 0
    assert json.loads(record_a.read_text(encoding="utf-8"))["codex_home"] == through_link

    other = tmp_path / "second"
    other.mkdir()
    fake_b, record_b = _fake_codex(other, thread_id=THREAD_B)
    assert _run_profile(
        tmp_path, fake=fake_b, codex_home=str(root / "profile"), state_dir=state_dir
    ) == 0
    argv = json.loads(record_b.read_text(encoding="utf-8"))["argv"]
    assert "resume" not in argv, f"a different home must not resume the first arc: {argv}"


def test_a_reset_that_finds_nothing_names_the_directory_it_searched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression: a reset aimed at the wrong state directory looked complete.

    Reproduced on 639de1256: with the watcher's thread file in a custom state
    directory, the documented reset without --state-dir searched the default
    one, printed nothing and exited 0, leaving the arc to be resumed by the
    next PR on that watcher.
    """
    empty = tmp_path / "default-state"

    assert _reset(empty, "foo") == 0

    assert f"no thread files for foo in {empty}" in capsys.readouterr().out


# --- Path spelling to thread key ---------------------------------------------
#
# The thread key must name the directory Codex opens. Every way a spelling can
# differ from that directory is one row: folded when it cannot change the
# directory, kept distinct when it can (`..` after a symlink), and hashed as
# filesystem bytes so no valid POSIX path can fail to key.

SPELLINGS = [
    # (second spelling, relative to a real tree root R, same home as R/codex?)
    ("{R}/codex/", True),
    ("{R}/./codex", True),
    ("{R}//codex", True),
    ("/{R}/codex", True),  # exactly two leading slashes
    ("{R}/x/../codex", True),  # x is a real directory
    ("{R}/alias", True),  # alias -> R/codex
    ("{R}/link/../codex", False),  # link -> R/elsewhere/sub, so this is R/elsewhere/codex
    ("{R}/Codex", False),
]


@pytest.mark.parametrize("second, same", SPELLINGS)
def test_path_spellings_key_the_directory_codex_opens(
    tmp_path: Path, second: str, same: bool
) -> None:
    root = tmp_path / "tree"
    for directory in ("codex", "Codex", "x", "elsewhere/sub", "elsewhere/codex"):
        (root / directory).mkdir(parents=True)
    (root / "alias").symlink_to(root / "codex")
    (root / "link").symlink_to(root / "elsewhere" / "sub")
    state_dir = tmp_path / "state"

    keyed = _profile_thread(state_dir, second.format(R=root))
    assert (keyed == _profile_thread(state_dir, str(root / "codex"))) is same


def test_a_retargeted_profile_link_does_not_share_an_arc(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: a key built from the spelling followed the link's name,
    not its target.

    Reproduced on 3eaeace38: with /profiles/current pointing at A and then
    retargeted to B, both wakes selected one thread file, so the B wake tried
    A's id under B, and the missing-session path would quarantine A's only
    pointer. `codex doctor --json` reports the link's target as CODEX_HOME,
    so Codex itself treats them as two homes.
    """
    profiles = tmp_path / "profiles"
    (profiles / "a").mkdir(parents=True)
    (profiles / "b").mkdir()
    current = profiles / "current"
    current.symlink_to(profiles / "a")
    state_dir = tmp_path / "state"

    fake_a, _ = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_a, codex_home=str(current), state_dir=state_dir) == 0

    current.unlink()
    current.symlink_to(profiles / "b")
    on_b = tmp_path / "on-b"
    on_b.mkdir()
    fake_b, record_b = _fake_codex(on_b, thread_id=THREAD_B)
    assert _run_profile(tmp_path, fake=fake_b, codex_home=str(current), state_dir=state_dir) == 0
    assert "resume" not in json.loads(record_b.read_text(encoding="utf-8"))["argv"]

    current.unlink()
    current.symlink_to(profiles / "a")
    back = tmp_path / "back"
    back.mkdir()
    fake_back, record_back = _fake_codex(back, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_back, codex_home=str(current), state_dir=state_dir) == 0
    argv = json.loads(record_back.read_text(encoding="utf-8"))["argv"]
    assert "resume" in argv and THREAD_A in argv, "switching the link back resumes A's arc"


def test_a_relative_repo_dir_is_keyed_against_the_process_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a relative --repo-dir was keyed as text.

    Reproduced on 8cbb93e12: with --repo-dir repo and inherited
    CODEX_HOME=rel, wakes started from /a and /b both keyed repo/rel, although
    Codex runs under /a/repo/rel and /b/repo/rel, so the second resumed the
    first home's id.
    """
    state_dir = tmp_path / "state"
    for name in ("a", "b"):
        (tmp_path / name / "repo").mkdir(parents=True)
    monkeypatch.setenv("CODEX_HOME", "rel")

    monkeypatch.chdir(tmp_path / "a")
    fake_a, _ = _fake_codex(tmp_path, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_a, state_dir=state_dir, repo=Path("repo")) == 0

    monkeypatch.chdir(tmp_path / "b")
    other = tmp_path / "other"
    other.mkdir()
    fake_b, record = _fake_codex(other, thread_id=THREAD_B)
    assert _run_profile(tmp_path, fake=fake_b, state_dir=state_dir, repo=Path("repo")) == 0

    assert "resume" not in json.loads(record.read_text(encoding="utf-8"))["argv"]


def test_a_non_utf8_profile_path_keys_logs_and_resumes(
    tmp_path: Path, repo_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression: a valid POSIX path with a non-UTF-8 byte crashed the wake.

    Reproduced on 8cbb93e12: an absolute --codex-home holding byte 0xff passed
    admission, then keying it raised UnicodeEncodeError, even on --dry-run.
    """
    home = os.fsdecode(bytes(tmp_path) + b"/co\xffdex")
    state_dir = tmp_path / "state"
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_A)

    assert runner.main([
        "--watcher-id", "slice-123", "--repo-dir", str(repo_dir),
        "--state-dir", str(state_dir), "--codex-bin", str(fake),
        "--codex-home", home, "--dry-run",
    ]) == 0
    assert "co\\xffdex" in capsys.readouterr().out

    assert _run_profile(tmp_path, fake=fake, codex_home=home, state_dir=state_dir) == 0
    again = tmp_path / "again"
    again.mkdir()
    fake_again, record_again = _fake_codex(again, thread_id=THREAD_A)
    assert _run_profile(tmp_path, fake=fake_again, codex_home=home, state_dir=state_dir) == 0
    argv = json.loads(record_again.read_text(encoding="utf-8"))["argv"]
    assert "resume" in argv and THREAD_A in argv
    assert "co\\xffdex" in (state_dir / "slice-123.codex-wake.log").read_text(encoding="utf-8")


def test_a_queued_wake_resolves_its_profile_after_taking_the_lock(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: the profile was resolved before waiting for the lock.

    Reproduced on f630a21ee: a wake queued behind a held lock resolved
    current -> A, the link was retargeted to B while it waited, and on getting
    the lock it launched Codex into B while keying A's thread file, so it
    resumed A's id under B.
    """
    profiles = tmp_path / "profiles"
    (profiles / "a").mkdir(parents=True)
    (profiles / "b").mkdir()
    current = profiles / "current"
    current.symlink_to(profiles / "a")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    a_file = _profile_thread(state_dir, str(profiles / "a"))
    a_file.write_text(THREAD_A + "\n", encoding="utf-8")
    b_file = _profile_thread(state_dir, str(profiles / "b"))
    fake, record = _fake_codex(tmp_path, thread_id=THREAD_B)
    log_path = state_dir / "slice-123.codex-wake.log"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("wake prompt", encoding="utf-8")
    stderr_file = tmp_path / "queued.stderr"

    with (state_dir / "slice-123.codex-wake.lock").open("w", encoding="utf-8") as held, \
            prompt_file.open("rb") as stdin, stderr_file.open("wb") as stderr:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        queued = subprocess.Popen(
            [
                sys.executable, str(SCRIPT), "--watcher-id", "slice-123",
                "--repo-dir", str(repo_dir), "--state-dir", str(state_dir),
                "--codex-bin", str(fake), "--codex-home", str(current),
            ],
            stdin=stdin, stdout=subprocess.DEVNULL, stderr=stderr,
        )
        deadline = time.monotonic() + 10
        # The log is opened just before the lock wait, after argument parsing.
        while not log_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)
        assert queued.poll() is None, "the wake must be waiting for the lock"
        current.unlink()
        current.symlink_to(profiles / "b")
    queued.wait(timeout=30)

    assert queued.returncode == 0, stderr_file.read_text(encoding="utf-8", errors="replace")
    assert "resume" not in json.loads(record.read_text(encoding="utf-8"))["argv"]
    assert runner.read_thread_id(b_file) == (THREAD_B, None)
    assert runner.read_thread_id(a_file) == (THREAD_A, None), "A's arc is untouched"


def test_dry_run_and_reset_threads_cannot_be_combined(tmp_path: Path) -> None:
    """Regression: --reset-threads --dry-run performed the reset.

    Reproduced on f630a21ee: the combination removed the watcher's thread
    file and exited 0, although a dry run promises to change nothing.
    """
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    keep = state_dir / "foo.codex-thread.0123456789abcdef"
    keep.write_text(THREAD_A + "\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exited:
        runner.main([
            "--watcher-id", "foo", "--state-dir", str(state_dir),
            "--reset-threads", "--dry-run",
        ])

    assert exited.value.code == 2
    assert keep.read_text(encoding="utf-8") == THREAD_A + "\n"


def test_an_unset_home_resolves_through_the_account_home(
    tmp_path: Path, repo_dir: Path
) -> None:
    """Regression: with HOME and CODEX_HOME both unset the key was "<unset>".

    Reproduced on 74f6baeff: a dry run with both removed keyed and logged
    codex_home=<unset>, one shared file for every such wake whatever account
    it ran as, and a different file from the same profile reached through
    HOME. Codex, like the OS, falls back to the account's home from the
    password database, so the runner does the same.
    """
    import pwd

    account = os.path.realpath(pwd.getpwuid(os.getuid()).pw_dir)
    env = {k: v for k, v in os.environ.items() if k not in ("HOME", "CODEX_HOME")}
    completed = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--watcher-id", "slice-123",
            "--repo-dir", str(repo_dir), "--state-dir", str(tmp_path / "state"),
            "--dry-run",
        ],
        env=env, capture_output=True, text=True, timeout=30, check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert f"codex_home={account}/.codex (derived from HOME)" in completed.stdout
    assert f"home={account} (account home)" in completed.stdout
    via_home = runner.resolve_profile(
        codex_home=None, agent_home=None, cwd=repo_dir, environ={"HOME": account}
    )
    keyed = runner.profile_thread_path(tmp_path / "state", "slice-123", via_home).name
    assert f"thread_file={keyed}" in completed.stdout, "same profile, same file as via HOME"
