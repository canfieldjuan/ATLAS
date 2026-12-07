"""The process, not the MCP session, owns the shared database pool.

Accepted contract: plans/PR-MCP-Shared-Database-Lifecycle.md (Slice A).

The database-backed tests serve the real read-only invoicing app through the
owner's HTTP runner on an ephemeral port, with the real ``DatabasePool``
pointed at a throwaway schema inside ATLAS_RECEIVABLES_TEST_DATABASE_URL, and
drive it with the SDK's own MCP clients.

This slice (A1) moves the three invoicing servers to the owner. The other
pool-using servers, the SSE runner and the structural closure scans follow in
the next slice (plans/PR-MCP-Shared-Pool-Owner.md, Deferred).
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from atlas_brain.mcp import _shared_database as shared_database
from atlas_brain.mcp import invoicing_readonly_server, invoicing_server

ROOT = Path(__file__).resolve().parents[1]
MCP_DIR = ROOT / "atlas_brain" / "mcp"
MIGRATIONS = ROOT / "atlas_brain" / "storage" / "migrations"
TOKEN = "shared-pool-test-token-0123456789abcdef"
EMPTY_LIST = {"invoices": [], "count": 0}


@pytest.fixture
async def throwaway_database(monkeypatch):
    """Point the real global DatabasePool at a throwaway schema; fresh owner."""
    asyncpg = pytest.importorskip("asyncpg")
    database_url = os.environ.get("ATLAS_RECEIVABLES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_RECEIVABLES_TEST_DATABASE_URL not set")

    import atlas_brain.storage.database as db_module
    from atlas_brain.storage.config import db_settings
    from atlas_brain.storage.repositories import invoice as invoice_repo_mod

    schema = f"shared_pool_{uuid4().hex}"
    admin = await asyncpg.connect(database_url)
    saved_pool = db_module._db_pool
    saved_owner = shared_database._OWNER
    saved_repo = invoice_repo_mod._invoice_repo
    saved_settings = (
        db_settings.enabled,
        db_settings.connection_string,
        db_settings.min_pool_size,
        db_settings.max_pool_size,
    )
    try:
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        await admin.execute(f'SET search_path TO "{schema}"')
        await admin.execute("CREATE TABLE contacts (id UUID PRIMARY KEY)")
        for name in ("045_invoices.sql", "047_invoice_extra_fields.sql"):
            await admin.execute((MIGRATIONS / name).read_text(encoding="utf-8"))
        separator = "&" if "?" in database_url else "?"
        db_settings.enabled = True
        db_settings.connection_string = f"{database_url}{separator}search_path={schema}"
        db_settings.min_pool_size = 1
        db_settings.max_pool_size = 3
        db_module._db_pool = db_module.DatabasePool()
        invoice_repo_mod._invoice_repo = None
        shared_database._OWNER = shared_database.SharedDatabaseOwner()
        monkeypatch.setenv("ATLAS_MCP_AUTH_TOKEN", TOKEN)
        monkeypatch.setenv("ATLAS_MCP_INVOICING_READONLY_AUTH_MODE", "bearer")
        yield db_module
    finally:
        await db_module._db_pool.close()
        db_module._db_pool = saved_pool
        shared_database._OWNER = saved_owner
        invoice_repo_mod._invoice_repo = saved_repo
        (
            db_settings.enabled,
            db_settings.connection_string,
            db_settings.min_pool_size,
            db_settings.max_pool_size,
        ) = saved_settings
        await admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await admin.close()


@pytest.fixture
def fresh_owner():
    """A fresh process-level owner with recording fakes (no database)."""
    events: list[str] = []
    pool = SimpleNamespace(is_initialized=False)

    async def init() -> None:
        events.append("init")
        await asyncio.sleep(0)
        pool.is_initialized = True

    async def close() -> None:
        events.append("close")
        pool.is_initialized = False

    owner = shared_database.SharedDatabaseOwner(
        init_database_fn=init, get_db_pool_fn=lambda: pool, close_database_fn=close
    )
    saved = shared_database._OWNER
    shared_database._OWNER = owner
    try:
        yield SimpleNamespace(owner=owner, events=events, pool=pool)
    finally:
        shared_database._OWNER = saved


@asynccontextmanager
async def _serving(app, prepare=None):
    """Serve ``app`` through the owner's HTTP runner on an ephemeral port."""
    import uvicorn

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
    )
    task = asyncio.create_task(
        shared_database.serve_http_with_shared_database(server, prepare, sockets=[sock])
    )
    try:
        for _ in range(250):
            if server.started or task.done():
                break
            await asyncio.sleep(0.02)
        if task.done():
            task.result()
        assert server.started
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", server, task
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=20)
        sock.close()


async def _streamable_session(stack: AsyncExitStack, url: str):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    read, write, _ = await stack.enter_async_context(
        streamablehttp_client(f"{url}/mcp", headers={"Authorization": f"Bearer {TOKEN}"})
    )
    session = await stack.enter_async_context(ClientSession(read, write))
    await session.initialize()
    return session


async def _list_invoices(session) -> dict:
    result = await session.call_tool("list_invoices", {})
    return json.loads(result.content[0].text)


async def _eventually(predicate, what: str) -> None:
    for _ in range(250):
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


@asynccontextmanager
async def _observed_session_exits(server):
    """Count completed per-session lifespan exits of the real FastMCP server.

    Wraps the low-level server's lifespan and delegates to the real one, so
    the count rises only after the real lifespan's exit has fully run (the
    point where the old code closed the pool).
    """
    lowlevel = server._mcp_server
    real_lifespan = lowlevel.lifespan
    exits: list[str] = []

    @asynccontextmanager
    async def observed(app):
        try:
            async with real_lifespan(app) as state:
                yield state
        finally:
            exits.append("exit")

    lowlevel.lifespan = observed
    try:
        yield exits
    finally:
        lowlevel.lifespan = real_lifespan


# --- criterion 1: a session ending keeps the pool for the others ---------


async def test_session_end_keeps_shared_pool_for_other_sessions(throwaway_database):
    db_module = throwaway_database
    invoicing_readonly_server.mcp._session_manager = None
    app = invoicing_readonly_server._streamable_http_app()

    async with _observed_session_exits(invoicing_readonly_server.mcp) as exits, _serving(app) as (
        url,
        _server,
        _task,
    ):
        pool_before = db_module.get_db_pool()._pool
        assert pool_before is not None
        async with AsyncExitStack() as stack_b:
            session_b = await _streamable_session(stack_b, url)
            async with AsyncExitStack() as stack_a:
                session_a = await _streamable_session(stack_a, url)
                assert await _list_invoices(session_a) == EMPTY_LIST
            # Session A was terminated; wait until its real lifespan exit has run.
            await _eventually(lambda: exits == ["exit"], "session A's lifespan exit")

            assert await _list_invoices(session_b) == EMPTY_LIST
            assert db_module.get_db_pool()._pool is pool_before
            assert db_module.get_db_pool().is_initialized


# --- criterion 3: concurrent session starts create one pool ---------------


async def test_concurrent_session_starts_create_one_pool(throwaway_database):
    db_module = throwaway_database
    owner = shared_database.get_shared_database()
    lifespan = invoicing_readonly_server._lifespan
    pools = []

    async def session() -> None:
        async with lifespan(invoicing_readonly_server.mcp):
            pools.append(db_module.get_db_pool()._pool)

    await asyncio.gather(*(session() for _ in range(20)))

    assert owner.pools_created == 1
    assert len({id(pool) for pool in pools}) == 1
    assert db_module.get_db_pool().is_initialized


async def test_waiters_share_a_failed_attempt_and_later_callers_retry(fresh_owner):
    attempts = []

    async def prepare(_pool) -> None:
        attempts.append("prepare")
        await asyncio.sleep(0.01)
        if len(attempts) == 1:
            raise RuntimeError("schema not ready")

    results = await asyncio.gather(
        *(fresh_owner.owner.ensure_ready(prepare) for _ in range(5)),
        return_exceptions=True,
    )
    assert attempts == ["prepare"], "waiters share the running attempt's result"
    assert all(isinstance(r, RuntimeError) for r in results)

    await fresh_owner.owner.ensure_ready(prepare)
    assert attempts == ["prepare", "prepare"], "a later caller starts a new attempt"


async def test_one_process_serves_one_preparation(fresh_owner):
    async def prepare_a(_pool) -> None:
        return None

    async def prepare_b(_pool) -> None:
        return None

    await fresh_owner.owner.ensure_ready(prepare_a)
    await fresh_owner.owner.ensure_ready(prepare_a)
    with pytest.raises(RuntimeError, match="different server"):
        await fresh_owner.owner.ensure_ready(prepare_b)
    with pytest.raises(RuntimeError, match="different server"):
        await fresh_owner.owner.ensure_ready(None)


# --- criterion 4: preparation runs once per process -----------------------


async def test_preparation_runs_once_per_process(fresh_owner):
    calls = []

    async def migrate(_pool) -> None:
        calls.append("migrate")

    async def ready(_pool) -> bool:
        calls.append("ready")
        return True

    prepare = functools.partial(
        invoicing_server._prepare_invoicing_database,
        run_migrations_fn=migrate,
        receivables_ready_fn=ready,
    )
    lifespan = shared_database.shared_database_lifespan(prepare)

    async def session() -> None:
        async with lifespan(object()):
            await asyncio.sleep(0)

    await session()
    await asyncio.gather(session(), session())

    assert calls == ["migrate", "ready"]
    assert fresh_owner.events == ["init"], "no session closes the pool"


# --- criterion 5: a failed required preparation fails startup -------------


async def test_required_preparation_failure_fails_startup(fresh_owner):
    import uvicorn

    served = []

    async def app(scope, receive, send):  # pragma: no cover - must never run
        served.append(scope["type"])

    async def prepare(_pool) -> None:
        raise RuntimeError("Invoicing MCP requires a complete receivables schema")

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0))
    with pytest.raises(RuntimeError, match="complete receivables schema"):
        await shared_database.serve_http_with_shared_database(server, prepare)

    assert served == [] and not server.started
    assert fresh_owner.events == ["init", "close"]


def test_required_preparation_failure_exits_the_entry_point_non_zero(tmp_path):
    """The real write-server entry point, with persistence disabled so its
    required preparation fails: the process must exit non-zero for systemd's
    Restart=on-failure, before binding its port."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "PYTHONPATH": str(ROOT),
        "ATLAS_DB_ENABLED": "false",
        "ATLAS_MCP_AUTH_TOKEN": TOKEN,
        "ATLAS_MCP_HOST": "127.0.0.1",
        "ATLAS_MCP_INVOICING_PORT": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "atlas_brain.mcp.invoicing_server", "--sse"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "requires an initialized database pool" in proc.stderr


# --- criterion 7: stdio closes the pool inside its own loop ---------------


def test_stdio_lifecycle_initializes_and_closes_once():
    database_url = os.environ.get("ATLAS_RECEIVABLES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_RECEIVABLES_TEST_DATABASE_URL not set")
    import atlas_brain.storage.database as db_module
    from atlas_brain.storage.config import db_settings

    saved = (db_module._db_pool, shared_database._OWNER, db_settings.enabled,
             db_settings.connection_string, db_settings.min_pool_size, db_settings.max_pool_size)
    seen = []

    class _StdioServer:
        async def run_stdio_async(self) -> None:
            seen.append(await db_module.get_db_pool().fetchval("SELECT 1"))

    try:
        db_settings.enabled = True
        db_settings.connection_string = database_url
        db_settings.min_pool_size = 1
        db_settings.max_pool_size = 2
        db_module._db_pool = db_module.DatabasePool()
        shared_database._OWNER = shared_database.SharedDatabaseOwner()

        shared_database.run_stdio_with_shared_database(_StdioServer())

        assert seen == [1]
        assert shared_database._OWNER.pools_created == 1
        assert not db_module._db_pool.is_initialized, "closed at exit, in its own loop"
    finally:
        (db_module._db_pool, shared_database._OWNER, db_settings.enabled,
         db_settings.connection_string, db_settings.min_pool_size,
         db_settings.max_pool_size) = saved


# --- criterion 9: shutdown closes the pool once, after the sessions -------


async def test_shutdown_closes_pool_after_sessions(throwaway_database):
    from mcp.server.fastmcp import FastMCP

    db_module = throwaway_database
    events: list[str] = []
    shared = shared_database.shared_database_lifespan()

    @asynccontextmanager
    async def recording_lifespan(server):
        async with shared(server):
            events.append("session-start")
            try:
                yield
            finally:
                events.append("session-end")

    probe = FastMCP("shared-pool-probe", lifespan=recording_lifespan)

    @probe.tool()
    async def ping() -> str:
        return str(await db_module.get_db_pool().fetchval("SELECT 1"))

    owner = shared_database.get_shared_database()
    real_close = owner._close_database

    async def recording_close() -> None:
        events.append("pool-close")
        await real_close()

    owner._close_database = recording_close

    async with AsyncExitStack() as stack:
        async with _serving(probe.streamable_http_app()) as (url, server, task):
            from mcp import ClientSession
            from mcp.client.streamable_http import streamablehttp_client

            read, write, _ = await stack.enter_async_context(streamablehttp_client(f"{url}/mcp"))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            assert (await session.call_tool("ping", {})).content[0].text == "1"
            # Leaving _serving stops uvicorn while this session is still open.

    assert events.count("pool-close") == 1
    assert events.index("pool-close") > events.index("session-end")
    assert not db_module.get_db_pool().is_initialized


_SIGTERM_SERVER = textwrap.dedent(
    """
    import pathlib, sys
    import uvicorn
    from mcp.server.fastmcp import FastMCP
    from atlas_brain.mcp import _shared_database as sd

    marker = pathlib.Path(sys.argv[1])

    class Pool:
        is_initialized = False

    pool = Pool()

    async def init():
        pool.is_initialized = True

    async def close():
        marker.write_text("closed")

    sd._OWNER = sd.SharedDatabaseOwner(
        init_database_fn=init, get_db_pool_fn=lambda: pool, close_database_fn=close
    )
    probe = FastMCP("sigterm-probe", lifespan=sd.shared_database_lifespan())
    sd.run_http_with_shared_database(
        uvicorn.Config(
            probe.streamable_http_app(),
            host="127.0.0.1",
            port=int(sys.argv[2]),
            log_level="warning",
        )
    )
    """
)


def test_sigterm_shutdown_closes_pool_before_exit(tmp_path):
    """systemd stops a unit with SIGTERM. uvicorn replays a captured SIGTERM
    on its way out of serve(), which ends the process before any code after
    serve() runs, so the close must happen in the app's lifespan shutdown."""
    marker = tmp_path / "closed"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "PYTHONPATH": str(ROOT),
    }
    proc = subprocess.Popen(
        [sys.executable, "-c", _SIGTERM_SERVER, str(marker), str(port)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise AssertionError(f"probe server did not start: {proc.communicate()}")
                time.sleep(0.1)
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    assert marker.exists() and marker.read_text() == "closed", stderr
    assert proc.returncode in (0, -signal.SIGTERM)


async def test_owner_close_is_idempotent(fresh_owner):
    await fresh_owner.owner.ensure_ready(None)
    await fresh_owner.owner.close()
    await fresh_owner.owner.close()
    assert fresh_owner.events == ["init", "close"]
