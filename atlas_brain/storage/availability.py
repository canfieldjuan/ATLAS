"""One owner for "is this failure an unavailable database?".

Contract: ``plans/PR-MCP-Shared-Database-Lifecycle.md`` (E1). The receivables
HTTP surfaces and the invoicing MCP tools all import this classifier, so one
outage is reported the same way everywhere. Outages are recognized by type,
typed at their producer where Atlas owns it:

* ``DatabaseUnavailableError`` and its subclass
  ``DatabasePoolNotInitializedError`` (raised by ``DatabasePool``);
* asyncpg's connection-level errors, and its ``InterfaceError`` only for the
  closed/uninitialized connection and pool states it reports by message;
* network-level ``OSError`` failures;
* a ``DatabaseOperationError`` whose typed ``cause`` is itself in this class.
  A wrapped constraint violation or programming error is not an outage.
"""

from __future__ import annotations

import errno
import socket

import asyncpg

from .exceptions import DatabaseOperationError, DatabaseUnavailableError

DATABASE_UNAVAILABLE_ERRORS = (
    DatabaseUnavailableError,
    asyncpg.PostgresConnectionError,
    asyncpg.CannotConnectNowError,
    asyncpg.TooManyConnectionsError,
    asyncpg.AdminShutdownError,
    asyncpg.CrashShutdownError,
)
_UNAVAILABLE_INTERFACE_PREFIXES = (
    "connection is closed",
    "pool is closed",
    "pool is closing",
    "pool is not initialized",
    "pool is being initialized, but not yet ready",
)
_UNAVAILABLE_INTERFACE_SUFFIXES = (
    ": the underlying connection is closed",
)
_NETWORK_UNAVAILABLE_ERRNOS = frozenset(
    {
        errno.ECONNABORTED,
        errno.ECONNREFUSED,
        errno.ECONNRESET,
        errno.EHOSTDOWN,
        errno.EHOSTUNREACH,
        errno.ENETDOWN,
        errno.ENETRESET,
        errno.ENETUNREACH,
        errno.ENOTCONN,
        errno.EPIPE,
        errno.ETIMEDOUT,
    }
)
# DatabaseOperationError wrappers are unwrapped through their typed ``cause``;
# the bound stops a pathological self-referencing chain.
_MAX_WRAPPED_CAUSES = 8


def is_database_unavailable_error(exc: BaseException) -> bool:
    """Return True when ``exc`` means the database itself is unavailable."""
    depth = 0
    while isinstance(exc, DatabaseOperationError):
        if depth == _MAX_WRAPPED_CAUSES:
            return False
        cause = exc.cause
        if not isinstance(cause, BaseException):
            return False
        exc = cause
        depth += 1
    if isinstance(exc, DATABASE_UNAVAILABLE_ERRORS):
        return True
    if isinstance(exc, asyncpg.InterfaceError):
        message = str(exc).casefold()
        return (
            any(
                message.startswith(prefix)
                for prefix in _UNAVAILABLE_INTERFACE_PREFIXES
            )
            or any(
                message.endswith(suffix)
                for suffix in _UNAVAILABLE_INTERFACE_SUFFIXES
            )
        )
    if isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror)):
        return True
    return isinstance(exc, OSError) and exc.errno in _NETWORK_UNAVAILABLE_ERRNOS
