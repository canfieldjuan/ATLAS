"""The process, not the MCP session, owns the shared database pool.

Contract: ``plans/PR-MCP-Shared-Database-Lifecycle.md``.

In mcp SDK 1.26.0 a FastMCP ``lifespan`` runs once per client session over
streamable HTTP and SSE. A lifespan that closes the process-global pool
therefore closes it under every other connected session. This module is the
only MCP code that opens or closes that pool:

* every pool-using server's FastMCP lifespan comes from
  :func:`shared_database_lifespan`, which only awaits the once-per-process
  readiness and never closes the pool;
* HTTP entry points run through :func:`run_http_with_shared_database`, which
  awaits readiness before uvicorn starts (so a failed preparation exits the
  process non-zero) and closes the pool after uvicorn has stopped the session
  manager;
* stdio entry points run through :func:`run_stdio_with_shared_database`,
  which closes the pool inside the event loop that created it.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

logger = logging.getLogger("atlas.mcp.shared_database")

Prepare = Callable[[Any], Awaitable[None]]


def _init_database() -> Awaitable[None]:
    from ..storage.database import init_database

    return init_database()


def _close_database() -> Awaitable[None]:
    from ..storage.database import close_database

    return close_database()


def _get_db_pool() -> Any:
    from ..storage.database import get_db_pool

    return get_db_pool()


class SharedDatabaseOwner:
    """Initialize and prepare the shared pool once per process; close it once.

    Readiness is serialized by one lock. Callers that wait while an attempt
    runs share its result: if it failed, they raise the same failure instead
    of starting a second attempt. A caller arriving after a failure starts a
    new attempt.
    """

    def __init__(
        self,
        *,
        init_database_fn: Callable[[], Awaitable[None]] = _init_database,
        get_db_pool_fn: Callable[[], Any] = _get_db_pool,
        close_database_fn: Callable[[], Awaitable[None]] = _close_database,
    ) -> None:
        self._init_database = init_database_fn
        self._get_db_pool = get_db_pool_fn
        self._close_database = close_database_fn
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._ready = False
        self._opened = False
        self._prepare: Optional[Prepare] = None
        self._failed_attempts = 0
        self._last_failure: Optional[Exception] = None
        self.pools_created = 0

    def _loop_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _check_same_preparation(self, prepare: Optional[Prepare]) -> None:
        if prepare is not self._prepare:
            raise RuntimeError(
                "The shared MCP database was prepared for a different server; "
                "one process serves one preparation"
            )

    async def ensure_ready(self, prepare: Optional[Prepare] = None) -> None:
        """Initialize the pool and run ``prepare`` once for this process."""
        if self._ready:
            self._check_same_preparation(prepare)
            return
        failures_seen = self._failed_attempts
        async with self._loop_lock():
            if self._ready:
                self._check_same_preparation(prepare)
                return
            if self._failed_attempts != failures_seen and self._last_failure is not None:
                raise self._last_failure
            try:
                await self._initialize_and_prepare(prepare)
            except Exception as exc:
                self._failed_attempts += 1
                self._last_failure = exc
                raise
            self._prepare = prepare
            self._ready = True
            logger.info("MCP shared database ready")

    async def _initialize_and_prepare(self, prepare: Optional[Prepare]) -> None:
        was_initialized = self._get_db_pool().is_initialized
        self._opened = True
        await self._init_database()
        pool = self._get_db_pool()
        if pool.is_initialized and not was_initialized:
            self.pools_created += 1
        if prepare is not None:
            await prepare(pool)

    async def close(self) -> None:
        """Close the shared pool once, when the process stops serving.

        Idempotent: the HTTP runner closes from the app's lifespan shutdown and
        again, as a backstop, after ``serve()``; only the first call closes.
        """
        self._ready = False
        self._prepare = None
        if not self._opened:
            return
        self._opened = False
        await self._close_database()


_OWNER = SharedDatabaseOwner()


def get_shared_database() -> SharedDatabaseOwner:
    """Return the process's one owner of the shared MCP database pool."""
    return _OWNER


def shared_database_lifespan(prepare: Optional[Prepare] = None):
    """Build a FastMCP lifespan that awaits readiness and never closes the pool."""

    @asynccontextmanager
    async def _lifespan(server: Any) -> AsyncIterator[None]:
        await get_shared_database().ensure_ready(prepare)
        yield

    return _lifespan


def _close_after_app_shutdown(app: Any) -> Any:
    """Wrap an ASGI app so its lifespan shutdown closes the shared pool.

    The close runs when the app reports ``lifespan.shutdown.complete`` (or
    ``failed``), i.e. after the MCP session manager has stopped every
    session, and before uvicorn's ``serve()`` returns. It cannot wait for
    ``serve()`` to return: after a SIGTERM, uvicorn restores the default
    handler and replays the signal on its way out of ``serve()``, which ends
    the process before any code after ``serve()`` runs.
    """

    async def wrapped(scope, receive, send):
        if scope["type"] != "lifespan":
            await app(scope, receive, send)
            return

        async def send_after_close(message):
            if message["type"] in ("lifespan.shutdown.complete", "lifespan.shutdown.failed"):
                await get_shared_database().close()
            await send(message)

        await app(scope, receive, send_after_close)

    return wrapped


async def serve_http_with_shared_database(
    server: Any,
    prepare: Optional[Prepare] = None,
    *,
    sockets: Optional[list] = None,
) -> None:
    """Await readiness, run the uvicorn ``server``, and close the pool once.

    Readiness runs before uvicorn rather than in the app's ASGI lifespan:
    uvicorn's ``Server.serve()`` returns normally after a lifespan startup
    failure, which would exit the process 0 and defeat ``Restart=on-failure``.
    Here a failed readiness raises out of the entry point instead.

    The pool closes in the app's lifespan shutdown, after the session manager
    has stopped (see ``_close_after_app_shutdown``). The ``finally`` is the
    backstop for paths where that shutdown never runs, such as a failed
    readiness or an app whose startup failed.
    """
    if server.config.loaded:
        raise RuntimeError("serve_http_with_shared_database needs an unloaded uvicorn config")
    server.config.app = _close_after_app_shutdown(server.config.app)
    owner = get_shared_database()
    try:
        await owner.ensure_ready(prepare)
        await server.serve(sockets=sockets)
        if not server.started:
            raise RuntimeError("MCP HTTP server stopped before it started serving")
    finally:
        await owner.close()


def run_http_with_shared_database(config: Any, prepare: Optional[Prepare] = None) -> None:
    """Synchronous HTTP entry point for ``if __name__ == "__main__"`` blocks."""
    import anyio
    import uvicorn

    anyio.run(serve_http_with_shared_database, uvicorn.Server(config), prepare)


async def serve_stdio_with_shared_database(server: Any, prepare: Optional[Prepare] = None) -> None:
    """Await readiness, run the stdio transport, then close in the same loop."""
    owner = get_shared_database()
    try:
        await owner.ensure_ready(prepare)
        await server.run_stdio_async()
    finally:
        await owner.close()


def run_stdio_with_shared_database(server: Any, prepare: Optional[Prepare] = None) -> None:
    """Synchronous stdio entry point for ``if __name__ == "__main__"`` blocks.

    The SDK's synchronous ``run()`` is not used: its ``anyio.run`` closes the
    event loop on return, and asyncpg's close needs the loop that created the
    pool.
    """
    import anyio

    anyio.run(serve_stdio_with_shared_database, server, prepare)
