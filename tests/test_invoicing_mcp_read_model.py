"""Invoicing MCP read model: the derived invoice facts have one owner.

Accepted contract: plans/PR-Invoicing-MCP-Small-Model-Contract.md (slice 1:
criterion 1, the get_invoice part of criterion 4, and the derived-fact
closure). The database tests run the real ``InvoiceRepository`` and the published tools on a
throwaway schema inside ATLAS_RECEIVABLES_TEST_DATABASE_URL, never the live
database. Module singletons are swapped by plain assignment, resolved through
``sys.modules`` at use time, and restored.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from atlas_brain.mcp import invoicing_readonly_server, invoicing_server

ROOT = Path(__file__).parents[1]
MIGRATIONS = ROOT / "atlas_brain/storage/migrations"
AS_OF = date(2026, 12, 7)


def _live(name: str):
    return importlib.import_module(name)


def _db():
    return _live("atlas_brain.storage.database")


# --- fixture ------------------------------------------------------------------


class _Ledger:
    def __init__(self, pool, admin, schema):
        self.pool = pool
        self.admin = admin
        self.schema = schema

    async def contact(self) -> UUID:
        contact_id = uuid4()
        await self.pool.execute("INSERT INTO contacts (id) VALUES ($1)", contact_id)
        return contact_id

    async def invoice(
        self,
        *,
        status: str = "sent",
        total: str = "100.00",
        paid: str = "0",
        due: date = AS_OF,
        source: str | None = None,
        contact_id: UUID | None = None,
        context: str | None = None,
        created_at: datetime | None = None,
        customer: str = "Seed Customer",
        issue: date = AS_OF - timedelta(days=30),
        items: int = 1,
    ) -> dict:
        number = f"T-{uuid4().hex[:12]}"
        lines = [{"description": f"visit {n}", "quantity": 1, "unit_price": 1} for n in range(items)]
        invoice_id = await self.pool.fetchval(
            """
            INSERT INTO invoices (invoice_number, customer_name, contact_id,
                business_context_id, line_items, total_amount, amount_paid,
                issue_date, due_date, status, source, created_at)
            VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7, $8, $9, $10, $11,
                COALESCE($12, clock_timestamp()))
            RETURNING id
            """,
            number, customer, contact_id, context, json.dumps(lines),
            Decimal(total), Decimal(paid), issue, due, status, source, created_at,
        )
        return {"id": invoice_id, "number": number, "status": status, "total": Decimal(total),
                "paid": Decimal(paid), "due": due, "source": source}

    async def clear(self) -> None:
        await self.pool.execute("DELETE FROM invoices")


@pytest.fixture
async def ledger():
    asyncpg = pytest.importorskip("asyncpg")
    database_url = os.environ.get("ATLAS_RECEIVABLES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_RECEIVABLES_TEST_DATABASE_URL not set")

    repos = _live("atlas_brain.storage.repositories.invoice")
    crm = _live("atlas_brain.services.crm_provider")
    saved = (_db()._db_pool, repos._invoice_repo, crm._crm_provider)
    schema = f"read_model_{uuid4().hex}"
    admin = await asyncpg.connect(database_url)
    pool = None
    try:
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        await admin.execute(f'SET search_path TO "{schema}"')
        await admin.execute(
            """
            CREATE TABLE contacts (
                id UUID PRIMARY KEY, email TEXT, phone TEXT,
                status TEXT NOT NULL DEFAULT 'active', business_context_id TEXT,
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
        repos._invoice_repo = None
        crm._crm_provider = None
        yield _Ledger(pool, admin, schema)
    finally:
        _db()._db_pool, repos._invoice_repo, crm._crm_provider = saved
        if pool is not None:
            await pool.close()
        await admin.execute("SET search_path TO public")
        await admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await admin.close()


def _repo():
    return _live("atlas_brain.storage.repositories.invoice").get_invoice_repo()


async def _call(server, name: str, arguments: dict) -> dict:
    result = await server.mcp.call_tool(name, arguments)
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


# --- criterion 1: the derived facts match an independent oracle -----------------


def _oracle(status: str, total: Decimal, paid: Decimal, due: date, source, as_of: date):
    owed_now = total - paid
    if status in ("draft", "void"):
        state = "not_owed"
    elif status == "paid":
        state = "paid"
    elif status in ("sent", "partial", "overdue"):
        if owed_now <= 0:
            state = "paid"
        elif paid > 0:
            state = "partial"
        elif paid == 0:
            state = "unpaid"
        else:
            state = "unknown"
    else:
        state = "unknown"
    owed = owed_now if state in ("unpaid", "partial") else Decimal(0)
    days = (as_of - due).days if owed > 0 and due < as_of else 0
    return state, float(owed), days, source == "test"


@pytest.mark.integration
async def test_invoice_derived_facts_match_oracle(ledger):
    expected = {}
    for status in ("draft", "sent", "partial", "overdue", "paid", "void", "disputed"):
        for paid in ("0", "40.00", "100.00", "130.00", "-5.00"):
            for due in (AS_OF - timedelta(days=10), AS_OF, AS_OF + timedelta(days=10)):
                for source in ("test", "manual", None):
                    seeded = await ledger.invoice(status=status, paid=paid, due=due, source=source)
                    expected[seeded["id"]] = _oracle(
                        status, seeded["total"], seeded["paid"], due, source, AS_OF
                    )

    for invoice_id, facts in expected.items():
        record = await _repo().get_invoice_record(invoice_id=invoice_id, as_of=AS_OF)
        invoice = record.invoice
        assert record.as_of == AS_OF
        assert (
            invoice["payment_state"], invoice["amount_owed"], invoice["days_past_due"], invoice["is_test"]
        ) == facts, (invoice["status"], invoice["amount_paid"], invoice["due_date"], invoice["source"])
        # V3: amount_owed > 0 exactly when the invoice is unpaid or partial.
        assert (invoice["amount_owed"] > 0) == (invoice["payment_state"] in ("unpaid", "partial"))


# --- criterion 4 (get_invoice): the full record plus the derived facts ----------


@pytest.mark.integration
@pytest.mark.parametrize("server", [invoicing_server, invoicing_readonly_server])
async def test_get_invoice_keeps_full_record_and_reports_facts(ledger, server):
    seeded = await ledger.invoice(paid="40.00", due=date.today() - timedelta(days=3), items=31)
    fixture = await ledger.invoice(source="test", due=date.today() + timedelta(days=5))

    for key in (seeded["number"], seeded["number"].lower(), str(seeded["id"])):
        detail = await _call(server, "get_invoice", {"invoice_id": key})
        invoice = detail["invoice"]
        assert detail["found"] is True and date.fromisoformat(detail["as_of"]) == date.today()
        assert len(invoice["line_items"]) == 31 and invoice["payments"] == []
        assert invoice["payment_state"] == "partial" and invoice["amount_owed"] == 60.0
        assert invoice["days_past_due"] == 3 and invoice["is_test"] is False

    detail = await _call(server, "get_invoice", {"invoice_id": fixture["number"]})
    assert detail["invoice"]["is_test"] is True and detail["invoice"]["days_past_due"] == 0
    assert await _call(server, "get_invoice", {"invoice_id": "INV-NOPE-0000"}) == {
        "found": False, "invoice": None,
    }


# --- closure: no MCP module computes a derived fact itself ------------------------

_SOURCE_FIELDS = {"amount_due", "amount_paid", "due_date", "source"}
_DERIVED_FIELDS = {"payment_state", "amount_owed", "days_past_due", "is_test"}


def _reaches_invoice_rows(tree: ast.AST) -> bool:
    """Import identity: the module imports the invoice repository or the
    invoicing server (which reads it)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.endswith("repositories.invoice"):
                return True
            if any(alias.name == "invoicing_server" for alias in node.names):
                return True
    return False


def _source_field_reads(node: ast.AST):
    formatted = {id(n) for f in ast.walk(node) if isinstance(f, ast.JoinedStr) for n in ast.walk(f)}
    for sub in ast.walk(node):
        if id(sub) in formatted:
            continue  # f-string formatting reads a value, it does not compute with it
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant):
            name = sub.slice.value
        elif (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
              and sub.func.attr == "get" and sub.args and isinstance(sub.args[0], ast.Constant)):
            name = sub.args[0].value
        elif isinstance(sub, ast.Name):
            name = sub.id
        elif isinstance(sub, ast.Attribute):
            name = sub.attr
        else:
            continue
        if name in _SOURCE_FIELDS:
            yield name


def _derived_fact_violations(source: str, label: str) -> list[str]:
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Compare, ast.BinOp, ast.AugAssign)):
            for name in _source_field_reads(node):
                found.append(f"{label}:{node.lineno} computes with {name}")
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value in _DERIVED_FIELDS:
                    ok = (isinstance(value, ast.Subscript) and isinstance(value.slice, ast.Constant)
                          and value.slice.value == key.value)
                    if not ok:
                        found.append(f"{label}:{node.lineno} sets {key.value} itself")
    return found


def test_derived_facts_single_owner():
    scanned, violations = [], []
    for path in sorted((ROOT / "atlas_brain/mcp").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if not _reaches_invoice_rows(ast.parse(source)):
            continue
        scanned.append(path.name)
        violations += _derived_fact_violations(source, str(path.relative_to(ROOT)))
    assert {"invoicing_server.py", "invoicing_readonly_server.py",
            "invoicing_draft_writer_server.py"} <= set(scanned)
    assert violations == []

    # Positive controls: the scan must catch each way a tool could compute a fact.
    caught = [
        'if inv["amount_due"] > 0: pass',
        'late = inv.get("due_date") < today',
        'left = row["total_amount"] - row["amount_paid"]',
        'test = invoice.source == "test"',
        'owed += amount_due',
        'out = {"amount_owed": inv["amount_due"]}',
        'out = {"is_test": False}',
        'out = {"payment_state": compute(inv)}',
    ]
    for snippet in caught:
        assert _derived_fact_violations(snippet, "control"), snippet
    allowed = [
        'out = {"amount_owed": row["amount_owed"], "is_test": row["is_test"]}',
        'text = f"Due Date: {due_date}" + "\\n"',
    ]
    for snippet in allowed:
        assert _derived_fact_violations(snippet, "control") == [], snippet


def test_database_tests_are_marked_integration():
    """Every test here that writes the throwaway database is an integration
    test, so `-m "not integration"` never selects it (AGENTS.md)."""
    import inspect
    import sys

    module = sys.modules[__name__]
    using_database = [
        name for name, test in vars(module).items()
        if name.startswith("test_") and callable(test)
        and "ledger" in inspect.signature(test).parameters
    ]
    assert using_database
    for name in using_database:
        marks = {mark.name for mark in getattr(vars(module)[name], "pytestmark", [])}
        assert "integration" in marks, name
