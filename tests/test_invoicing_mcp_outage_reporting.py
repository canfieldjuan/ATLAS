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

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from atlas_brain.mcp import invoicing_readonly_server, invoicing_server
from atlas_brain.services import crm_provider as crm_provider_mod
from atlas_brain.storage import database as db_module
from atlas_brain.storage.repositories import invoice as invoice_repo_mod

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = ROOT / "atlas_brain" / "storage" / "migrations"
DATABASE_UNAVAILABLE = {
    "success": False,
    "error_code": "database_unavailable",
    "retryable": True,
    "error": "The invoicing database is unavailable; retry shortly.",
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
            db_module._db_pool,
            invoice_repo_mod._invoice_repo,
            crm_provider_mod._crm_provider,
            invoicing_server._sent_evidence_transport,
        )

    def restore(self):
        (
            db_module._db_pool,
            invoice_repo_mod._invoice_repo,
            crm_provider_mod._crm_provider,
            invoicing_server._sent_evidence_transport,
        ) = self._saved


@pytest.fixture
def dead_pool():
    """A real DatabasePool that was never initialized: the incident's state."""
    swap = _Swap()
    db_module._db_pool = db_module.DatabasePool()
    invoice_repo_mod._invoice_repo = None
    crm_provider_mod._crm_provider = None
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
    (("get_invoice", {"invoice_id": str(uuid4())}), ("customer_balance", {"email": "someone@example.test"})),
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
        wrapped = db_module.DatabasePool()
        wrapped._pool = pool
        wrapped._initialized = True
        db_module._db_pool = wrapped
        invoice_repo_mod._invoice_repo = None
        crm_provider_mod._crm_provider = None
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

    live_pool = db_module._db_pool
    db_module._db_pool = db_module.DatabasePool()
    try:
        down = await _call(invoicing_server, tool, {"email": "known@example.test"})
    finally:
        db_module._db_pool = live_pool
    assert down == DATABASE_UNAVAILABLE


class _UnavailableCRM:
    async def search_contacts(self, **kwargs):
        raise ConnectionResetError("contacts query lost its connection")


async def test_create_invoice_does_not_drop_the_contact_during_an_outage(ledger):
    """'Not found' creates the invoice without a contact (today's behavior);
    an outage during the contact lookup must not, even with invoices up."""
    crm_provider_mod._crm_provider = _UnavailableCRM()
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
    assert await db_module.get_db_pool().fetchval("SELECT count(*) FROM invoices") == 0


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
    invoice_repo_mod._invoice_repo = _ExplodingRepo()
    assert await _call(invoicing_server, "get_invoice", {"invoice_id": str(uuid4())}) == {
        "found": False,
        "invoice": None,
        "error": "Internal error",
        "error_code": "internal_error",
        "retryable": False,
    }
    assert await _call(invoicing_server, "list_invoices", {}) == {
        "invoices": [],
        "count": 0,
        "error": "Internal error",
        "error_code": "internal_error",
        "retryable": False,
    }


async def test_unexpected_contact_lookup_failure_is_never_not_found(dead_pool):
    crm_provider_mod._crm_provider = _ExplodingCRM()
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
