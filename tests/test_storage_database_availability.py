"""One typed, single-owner answer to "is the database unavailable?".

Accepted contract: plans/PR-MCP-Shared-Database-Lifecycle.md (E1; Slice B,
criteria 13 to 16). Every test uses the real ``DatabasePool`` and the real
receivables HTTP wrappers; nothing is patched.
"""

from __future__ import annotations

import ast
import errno
import itertools
from pathlib import Path

import pytest
from fastapi import HTTPException

from atlas_brain.storage.availability import is_database_unavailable_error
from atlas_brain.storage.database import DatabasePool
from atlas_brain.storage.exceptions import (
    DatabaseOperationError,
    DatabasePoolNotInitializedError,
    DatabaseUnavailableError,
)

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "atlas_brain"


async def _acquire(pool):
    return await pool.acquire()


async def _acquire_raw(pool):
    return await pool.acquire_raw()


async def _execute(pool):
    return await pool.execute("SELECT 1")


async def _executemany(pool):
    return await pool.executemany("SELECT $1", [(1,)])


async def _fetch(pool):
    return await pool.fetch("SELECT 1")


async def _fetchrow(pool):
    return await pool.fetchrow("SELECT 1")


async def _fetchval(pool):
    return await pool.fetchval("SELECT 1")


async def _transaction(pool):
    async with pool.transaction():
        raise AssertionError("an uninitialized pool must not open a transaction")


# --- criterion 14: typed at the producer ----------------------------------


@pytest.mark.parametrize(
    "call",
    (_acquire, _acquire_raw, _execute, _executemany, _fetch, _fetchrow, _fetchval, _transaction),
)
async def test_uninitialized_pool_raises_typed_unavailable_error(call):
    with pytest.raises(DatabasePoolNotInitializedError) as caught:
        await call(DatabasePool())

    error = caught.value
    assert isinstance(error, DatabaseUnavailableError)
    assert isinstance(error, RuntimeError), "existing `except RuntimeError` still catches it"
    assert str(error).startswith("Database pool not initialized")
    assert is_database_unavailable_error(error)


def test_untyped_not_initialized_text_is_not_matched():
    """Only the typed producer counts; no message-text matching was added."""
    assert not is_database_unavailable_error(RuntimeError("Database pool not initialized"))


# --- criterion 15: a wrapped error is classified by its typed cause -------


def _wrapped(cause: Exception, depth: int = 1) -> DatabaseOperationError:
    error: Exception = cause
    for _ in range(depth):
        error = DatabaseOperationError("get invoice by id", error)
    return error


def test_operation_error_classified_by_cause():
    asyncpg = pytest.importorskip("asyncpg")

    unavailable = (
        asyncpg.PostgresConnectionError("connection lost"),
        asyncpg.InterfaceError("connection is closed"),
        ConnectionResetError("database socket reset"),
        DatabasePoolNotInitializedError(),
        DatabaseUnavailableError("get invoice by id"),
    )
    for cause in unavailable:
        assert is_database_unavailable_error(_wrapped(cause)), cause

    not_outages = (
        asyncpg.UniqueViolationError("duplicate key value"),
        asyncpg.InterfaceError("cannot perform operation: another operation is in progress"),
        ValueError("bad invoice id"),
        Exception("No row returned"),
    )
    for cause in not_outages:
        assert not is_database_unavailable_error(_wrapped(cause)), cause


def test_wrapped_cause_depth_is_bounded_on_both_sides():
    reset = ConnectionResetError("database socket reset")
    assert is_database_unavailable_error(_wrapped(reset, depth=8))
    assert not is_database_unavailable_error(_wrapped(reset, depth=9))


# --- criterion 16: both receivables surfaces answer 503 -------------------


def _receivables_surfaces():
    from atlas_brain.api.invoicing import receivables as invoicing_routes
    from atlas_brain.eom_api import receivables as eom_routes

    return (invoicing_routes, eom_routes)


@pytest.mark.parametrize("surface", range(2))
async def test_receivables_uninitialized_pool_returns_503(surface):
    routes = _receivables_surfaces()[surface]

    with pytest.raises(HTTPException) as uninitialized:
        await routes._call(DatabasePool().fetch("SELECT 1"))
    assert uninitialized.value.status_code == 503
    assert uninitialized.value.detail["code"] == "database_unavailable"

    async def wrapped_connection_failure():
        raise _wrapped(ConnectionResetError("database socket reset"))

    with pytest.raises(HTTPException) as wrapped:
        await routes._call(wrapped_connection_failure())
    assert wrapped.value.status_code == 503
    assert wrapped.value.detail["code"] == "database_unavailable"

    async def wrapped_programming_error():
        raise _wrapped(ValueError("bad invoice id"))

    with pytest.raises(DatabaseOperationError):
        await routes._call(wrapped_programming_error())


# --- criterion 13: the classifier has one owner ---------------------------

_CLASSIFIER_NAMES = {"is_database_unavailable_error", "_is_database_unavailable_error"}


def _defines_classifier(source: str) -> bool:
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _CLASSIFIER_NAMES
        for node in ast.walk(ast.parse(source))
    )


def _imports_shared_classifier(source: str) -> bool:
    return any(
        isinstance(node, ast.ImportFrom)
        and (node.module or "").endswith("storage.availability")
        and any(alias.name == "is_database_unavailable_error" for alias in node.names)
        for node in ast.walk(ast.parse(source))
    )


def test_unavailable_classifier_single_owner():
    assert _defines_classifier("def _is_database_unavailable_error(exc):\n    return False\n")

    owner = ATLAS / "storage" / "availability.py"
    assert _defines_classifier(owner.read_text(encoding="utf-8"))

    definers = sorted(
        str(path.relative_to(ROOT))
        for path in ATLAS.rglob("*.py")
        if path != owner and _defines_classifier(path.read_text(encoding="utf-8"))
    )
    assert definers == []

    for relative in (
        "atlas_brain/eom_api/receivables.py",
        "atlas_brain/api/invoicing/receivables.py",
        "atlas_brain/mcp/invoicing_server.py",
    ):
        assert _imports_shared_classifier((ROOT / relative).read_text(encoding="utf-8")), relative


# --- class closure for availability.py: generated inputs, spec oracle -----
#
# Axes: exception families x wrappers (DatabaseOperationError nesting depth)
# x interface-message tokens under casing and affix modifiers. The oracle is
# written from the contract's E1 list, independently of availability.py, so
# a drift in the moved rules fails here.

_ORACLE_INTERFACE_PREFIXES = (
    "connection is closed",
    "pool is closed",
    "pool is closing",
    "pool is not initialized",
    "pool is being initialized, but not yet ready",
)
_ORACLE_INTERFACE_SUFFIXES = (": the underlying connection is closed",)
_MAX_ORACLE_DEPTH = 8


def _exception_families(asyncpg):
    """(family, factory, oracle verdict) for every typed outage and near miss."""
    return (
        ("pool not initialized", DatabasePoolNotInitializedError, True),
        ("database unavailable", lambda: DatabaseUnavailableError("op"), True),
        ("postgres connection", lambda: asyncpg.PostgresConnectionError("lost"), True),
        ("cannot connect now", lambda: asyncpg.CannotConnectNowError("starting"), True),
        ("too many connections", lambda: asyncpg.TooManyConnectionsError("full"), True),
        ("admin shutdown", lambda: asyncpg.AdminShutdownError("stop"), True),
        ("crash shutdown", lambda: asyncpg.CrashShutdownError("crash"), True),
        ("connection reset", lambda: ConnectionResetError("reset"), True),
        ("timeout", lambda: TimeoutError("slow"), True),
        ("network unreachable", lambda: OSError(errno.ENETUNREACH, "unreachable"), True),
        ("unique violation", lambda: asyncpg.UniqueViolationError("duplicate"), False),
        ("undefined table", lambda: asyncpg.UndefinedTableError("no table"), False),
        ("value error", lambda: ValueError("bad"), False),
        ("untyped runtime", lambda: RuntimeError("Database pool not initialized"), False),
        ("permission denied", lambda: PermissionError(errno.EACCES, "denied"), False),
    )


def _interface_tokens():
    """(message, anchor) pairs: anchor is where the spec recognizes it."""
    anchored = [(text, "start") for text in _ORACLE_INTERFACE_PREFIXES]
    anchored += [(f"cannot call Transaction.__aexit__(){suffix}", "end") for suffix in _ORACLE_INTERFACE_SUFFIXES]
    anchored += [
        ("cannot perform operation: another operation is in progress", None),
        ("the server returned an unexpected message", None),
    ]
    return anchored


def _token_modifiers():
    """(modifier, apply, which anchors survive it)."""
    return (
        ("as is", lambda message: message, {"start", "end"}),
        ("upper case", str.upper, {"start", "end"}),
        ("leading text", lambda message: "warning: " + message, {"end"}),
        ("trailing text", lambda message: message + " (retrying)", {"start"}),
    )


def _oracle_cases(asyncpg):
    for family, factory, expected in _exception_families(asyncpg):
        yield family, factory, expected
    for (message, anchor), (modifier, apply, surviving) in itertools.product(
        _interface_tokens(), _token_modifiers()
    ):
        text = apply(message)
        expected = anchor is not None and anchor in surviving
        yield f"interface {modifier}: {message}", (lambda text=text: asyncpg.InterfaceError(text)), expected


def test_availability_classifier_matches_spec_oracle_across_wrappers():
    asyncpg = pytest.importorskip("asyncpg")
    wrapper_depths = range(0, _MAX_ORACLE_DEPTH + 2)
    checked = 0
    for (case, factory, base_expected), depth in itertools.product(_oracle_cases(asyncpg), wrapper_depths):
        error = factory()
        for _ in range(depth):
            error = DatabaseOperationError("op", error)
        expected = base_expected and depth <= _MAX_ORACLE_DEPTH
        assert is_database_unavailable_error(error) is expected, (case, depth)
        checked += 1
    assert checked == (15 + 8 * 4) * (_MAX_ORACLE_DEPTH + 2)

