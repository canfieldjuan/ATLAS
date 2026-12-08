"""Invoicing MCP tools report an unavailable database as itself.

Accepted contract: plans/PR-MCP-Shared-Database-Lifecycle.md (E1 to E3;
Slice B, criteria 10 to 12). The 2026-12-06 incident: with the shared pool
closed, contact resolution answered "Customer not found" and other tools a
bare "Internal error". These tests call the published tools through FastMCP
with a real, never-initialized ``DatabasePool`` and, for the three-outcome
test, a real pool on a throwaway schema inside
ATLAS_RECEIVABLES_TEST_DATABASE_URL. Nothing is patched: module singletons
are swapped by plain assignment and restored.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from atlas_brain.mcp import invoicing_readonly_server, invoicing_server


def _live(name: str):
    """The module now in ``sys.modules``.

    The tools resolve their CRM provider, repositories and pool through
    ``sys.modules`` at call time, and an earlier test in a full run can leave a
    re-imported copy there. A module bound when this file was imported would
    then be an orphan, and a swap made on it would never reach the tool.
    """
    return importlib.import_module(name)


def _db():
    return _live("atlas_brain.storage.database")


def _invoice_repos():
    return _live("atlas_brain.storage.repositories.invoice")


def _crm_providers():
    return _live("atlas_brain.services.crm_provider")

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = ROOT / "atlas_brain" / "storage" / "migrations"
DATABASE_UNAVAILABLE = {
    "success": False,
    "error_code": "database_unavailable",
    "retryable": True,
    "error": "The invoicing database is unavailable; retry shortly.",
}
OUTCOME_UNKNOWN = {
    "success": False,
    "error_code": "database_unavailable",
    "retryable": False,
    "outcome": "unknown",
    "error": (
        "The invoicing database became unavailable during this change, so it "
        "may or may not have been saved. Check before retrying."
    ),
}


async def _call(server, name: str, arguments: dict) -> dict:
    try:
        result = await server.mcp.call_tool(name, arguments)
    except ToolError as exc:  # pragma: no cover - surfaces as a test failure
        return {"tool_error": str(exc)}
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


class _UnreachableGmail:
    async def get_sent_message_evidence(self, message_id):  # pragma: no cover
        raise AssertionError("an outage must stop restore before any Gmail read")


class _Swap:
    """Swap module singletons by plain assignment and restore them."""

    def __init__(self):
        self._saved = (
            _db()._db_pool,
            _invoice_repos()._invoice_repo,
            _crm_providers()._crm_provider,
            invoicing_server._sent_evidence_transport,
        )

    def restore(self):
        (
            _db()._db_pool,
            _invoice_repos()._invoice_repo,
            _crm_providers()._crm_provider,
            invoicing_server._sent_evidence_transport,
        ) = self._saved


@pytest.fixture
def dead_pool():
    """A real DatabasePool that was never initialized: the incident's state."""
    swap = _Swap()
    _db()._db_pool = _db().DatabasePool()
    _invoice_repos()._invoice_repo = None
    _crm_providers()._crm_provider = None
    invoicing_server._sent_evidence_transport = _UnreachableGmail
    try:
        yield
    finally:
        swap.restore()


# --- criterion 10: an unavailable database is reported as such ------------

_UNAVAILABLE_CALLS = (
    ("get_invoice", {"invoice_id": str(uuid4())}),
    ("list_invoices", {}),
    ("search_invoices", {"keyword": "anything"}),
    ("customer_balance", {"email": "someone@example.test"}),
    ("payment_history", {"email": "someone@example.test"}),
    ("list_pending_drafts", {}),
    ("receivables_summary", {}),
    ("record_payment", {"invoice_id": str(uuid4()), "amount": 10.0}),
    (
        "restore_voided_invoice",
        {
            "invoice_id": str(uuid4()),
            "gmail_message_id": "m1",
            "reason": "Emailed from Gmail",
            "idempotency_key": "outage-probe",
        },
    ),
)


@pytest.mark.parametrize(("tool", "arguments"), _UNAVAILABLE_CALLS, ids=[c[0] for c in _UNAVAILABLE_CALLS])
async def test_invoicing_tools_report_database_unavailable(dead_pool, tool, arguments):
    assert await _call(invoicing_server, tool, arguments) == DATABASE_UNAVAILABLE


@pytest.mark.parametrize(
    ("tool", "arguments"),
    (
        ("get_invoice", {"invoice_id": str(uuid4())}),
        ("customer_balance", {"email": "someone@example.test"}),
        ("receivables_summary", {}),
    ),
)
async def test_readonly_tools_report_database_unavailable(dead_pool, tool, arguments):
    assert await _call(invoicing_readonly_server, tool, arguments) == DATABASE_UNAVAILABLE


# --- criterion 11: contact resolution has three outcomes ------------------


@pytest.fixture
async def ledger():
    asyncpg = pytest.importorskip("asyncpg")
    database_url = os.environ.get("ATLAS_RECEIVABLES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_RECEIVABLES_TEST_DATABASE_URL not set")

    swap = _Swap()
    schema = f"outage_reporting_{uuid4().hex}"
    admin = await asyncpg.connect(database_url)
    pool = None
    try:
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        await admin.execute(f'SET search_path TO "{schema}"')
        await admin.execute(
            """
            CREATE TABLE contacts (
                id UUID PRIMARY KEY,
                email TEXT,
                phone TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                business_context_id TEXT,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        for name in (
            "045_invoices.sql",
            "047_invoice_extra_fields.sql",
            "344_receivables_payments.sql",
            "345_receivables_event_key_lookup.sql",
            "368_receivables_payment_check_metadata.sql",
            "369_receivables_payment_receipt_outbox.sql",
        ):
            await admin.execute((MIGRATIONS / name).read_text(encoding="utf-8"))
        pool = await asyncpg.create_pool(
            database_url, min_size=1, max_size=3, server_settings={"search_path": schema}
        )
        wrapped = _db().DatabasePool()
        wrapped._pool = pool
        wrapped._initialized = True
        _db()._db_pool = wrapped
        _invoice_repos()._invoice_repo = None
        _crm_providers()._crm_provider = None
        contact = uuid4()
        await pool.execute(
            "INSERT INTO contacts (id, email) VALUES ($1, 'known@example.test')", contact
        )
        yield contact
    finally:
        swap.restore()
        if pool is not None:
            await pool.close()
        await admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await admin.close()


@pytest.mark.parametrize("tool", ("customer_balance", "payment_history"))
async def test_contact_resolution_three_outcomes(ledger, tool):
    found = await _call(invoicing_server, tool, {"email": "KNOWN@example.test"})
    assert found["found"] is True and "error" not in found

    missing = await _call(invoicing_server, tool, {"email": "nobody@example.test"})
    assert missing == {"found": False, "error": "Customer not found", "error_code": "customer_not_found"}

    live_pool = _db()._db_pool
    _db()._db_pool = _db().DatabasePool()
    try:
        down = await _call(invoicing_server, tool, {"email": "known@example.test"})
    finally:
        _db()._db_pool = live_pool
    assert down == DATABASE_UNAVAILABLE


class _UnavailableCRM:
    async def search_contacts(self, **kwargs):
        raise ConnectionResetError("contacts query lost its connection")


async def test_create_invoice_does_not_drop_the_contact_during_an_outage(ledger):
    """'Not found' creates the invoice without a contact (today's behavior);
    an outage during the contact lookup must not, even with invoices up."""
    _crm_providers()._crm_provider = _UnavailableCRM()
    result = await _call(
        invoicing_server,
        "create_invoice",
        {
            "customer_name": "Outage Probe",
            "customer_email": "known@example.test",
            "line_items": [{"description": "Cleaning", "quantity": 1, "unit_price": 100}],
        },
    )
    assert result == DATABASE_UNAVAILABLE
    assert await _db().get_db_pool().fetchval("SELECT count(*) FROM invoices") == 0


# --- criterion 12: other failures keep "Internal error", now coded --------


class _ExplodingRepo:
    def __getattr__(self, name):
        async def explode(*args, **kwargs):
            raise ValueError(f"unexpected failure in {name}")

        return explode


class _ExplodingCRM:
    async def search_contacts(self, **kwargs):
        raise ValueError("unexpected CRM failure")


async def test_unexpected_error_keeps_internal_error(dead_pool):
    _invoice_repos()._invoice_repo = _ExplodingRepo()
    assert await _call(invoicing_server, "get_invoice", {"invoice_id": str(uuid4())}) == {
        "found": False,
        "invoice": None,
        "error": "Internal error",
        "error_code": "internal_error",
        "retryable": False,
    }
    assert await _call(invoicing_server, "list_invoices", {}) == {
        "invoices": [],
        "error": "Internal error",
        "error_code": "internal_error",
        "retryable": False,
    }


async def test_unexpected_contact_lookup_failure_is_never_not_found(dead_pool):
    _crm_providers()._crm_provider = _ExplodingCRM()
    assert await _call(invoicing_server, "customer_balance", {"email": "someone@example.test"}) == {
        "found": False,
        "balance": None,
        "error": "Internal error",
        "error_code": "internal_error",
        "retryable": False,
    }
    result = await _call(
        invoicing_server,
        "create_service",
        {"service_name": "Weekly clean", "calendar_keyword": "probe", "rate": 100.0, "email": "someone@example.test"},
    )
    assert result["error"] == "Internal error" and result["error_code"] == "internal_error"


# --- E4, criterion 17: a write a repeat would duplicate is not retryable ---


class _OutageOn:
    """A repository whose named methods lose their connection; any other call
    is a test failure, so the tool must reach the write step it names."""

    def __init__(self, *failing, lookup=None):
        self._failing = set(failing)
        self._lookup = lookup

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            if name in self._failing:
                raise ConnectionResetError(f"connection lost in {name}")
            if name in ("get_by_id", "get_by_number") and self._lookup is not None:
                return self._lookup
            raise AssertionError(f"unexpected repository call {name}")

        return call


def _found_invoice():
    return {"id": uuid4(), "invoice_number": "OUTAGE-PROBE", "contact_id": None, "status": "sent"}


class _KnownContactCRM:
    """The customer lookup succeeds, so the outage under test is the write's."""

    async def get_contact(self, contact_id, **kwargs):
        return {"id": contact_id}


async def test_unsafe_writes_report_outcome_unknown(dead_pool):
    from atlas_brain.storage.repositories import customer_service as service_repo_mod

    contact = str(uuid4())
    # The contact_id is checked to exist before a write begins (contract C2).
    _crm_providers()._crm_provider = _KnownContactCRM()
    _invoice_repos()._invoice_repo = _OutageOn("create")
    created = await _call(
        invoicing_server,
        "create_invoice",
        {"customer_name": "Outage Probe", "contact_id": contact, "line_items": [{"description": "x", "quantity": 1, "unit_price": 1}]},
    )
    assert created == OUTCOME_UNKNOWN

    saved_service_repo = service_repo_mod._customer_service_repo
    service_repo_mod._customer_service_repo = _OutageOn("create")
    try:
        service = await _call(
            invoicing_server,
            "create_service",
            {"service_name": "Weekly clean", "calendar_keyword": "probe", "rate": 100.0, "contact_id": contact},
        )
    finally:
        service_repo_mod._customer_service_repo = saved_service_repo
    assert service == OUTCOME_UNKNOWN

    invoice = _found_invoice()
    _invoice_repos()._invoice_repo = _OutageOn("record_payment_with_outcome", lookup=invoice)
    payment = {"invoice_id": str(invoice["id"]), "amount": 10.0}
    assert await _call(invoicing_server, "record_payment", payment) == OUTCOME_UNKNOWN
    keyed = {**payment, "idempotency_key": "outage-retry-key"}
    assert await _call(invoicing_server, "record_payment", keyed) == DATABASE_UNAVAILABLE

    _invoice_repos()._invoice_repo = _OutageOn("get_by_id")
    assert await _call(invoicing_server, "record_payment", payment) == DATABASE_UNAVAILABLE, (
        "an outage before the write began stays retryable"
    )


# --- E4, criterion 18: committed, then the invoice re-read failed ---------


class _RefreshOutage:
    """The real repository, except that its second invoice read (the re-read
    after the payment commits) loses its connection."""

    def __init__(self, real):
        self._real = real
        self.reads = 0

    async def get_by_id(self, *args, **kwargs):
        self.reads += 1
        if self.reads == 2:
            raise ConnectionResetError("connection lost after the payment committed")
        return await self._real.get_by_id(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


async def test_record_payment_refresh_outage_reports_success_once(ledger):
    contact = ledger
    created = await _call(
        invoicing_server,
        "create_invoice",
        {
            "customer_name": "Refresh Probe",
            "contact_id": str(contact),
            "line_items": [{"description": "Cleaning", "quantity": 1, "unit_price": 100}],
        },
    )
    assert created["success"] is True
    invoice_id = created["invoice"]["id"]
    sent = await _call(invoicing_server, "send_invoice", {"invoice_id": str(invoice_id), "method": "manual"})
    assert sent["success"] is True, "a draft is not open for payment"

    _invoice_repos()._invoice_repo = _RefreshOutage(_invoice_repos().get_invoice_repo())
    result = await _call(invoicing_server, "record_payment", {"invoice_id": str(invoice_id), "amount": 25.0})

    assert result["success"] is True
    assert result["invoice_status"] == "unknown"
    assert "retryable" not in result
    rows = await _db().get_db_pool().fetchval(
        "SELECT count(*) FROM invoice_payments WHERE invoice_id = $1", invoice_id
    )
    assert rows == 1


# --- E4, criterion 19: every published tool declares its retry class ------

_RETRY_CLASSES = {"read", "state_setting", "keyed", "repeat_duplicating"}


def _undeclared(names, table):
    return sorted(set(names) - set(table))


async def test_every_invoicing_tool_declares_a_retry_class():
    from atlas_brain.mcp import invoicing_draft_writer_server

    table = invoicing_server.TOOL_RETRY_CLASSES
    assert _undeclared({"a_new_write_tool"}, table) == ["a_new_write_tool"], "the check must catch a new tool"
    assert set(table.values()) <= _RETRY_CLASSES

    registered = {}
    for server in (invoicing_server, invoicing_readonly_server, invoicing_draft_writer_server):
        registered[server.__name__] = {tool.name for tool in await server.mcp.list_tools()}
    published = set().union(*registered.values())

    assert _undeclared(published, table) == []
    assert sorted(set(table) - published) == [], "no stale entries"
    assert {table[name] for name in registered[invoicing_readonly_server.__name__]} == {"read"}

