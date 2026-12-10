"""Invoicing MCP read model: derived facts, compact rows, honest paging.

Accepted contract: plans/PR-Invoicing-MCP-Small-Model-Contract.md (slice 1:
criteria 1 to 6, the derived-fact closure, and the snapshot mutation). The database tests run the real ``InvoiceRepository`` and the published tools on a
throwaway schema inside ATLAS_RECEIVABLES_TEST_DATABASE_URL, never the live
database. Module singletons are swapped by plain assignment, resolved through
``sys.modules`` at use time, and restored.
"""

from __future__ import annotations

import ast
import base64
import importlib
import itertools
import json
import os
import re
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import ValidationError

from atlas_brain.mcp import invoicing_draft_writer_server, invoicing_readonly_server, invoicing_server

ROOT = Path(__file__).parents[1]
MIGRATIONS = ROOT / "atlas_brain/storage/migrations"
AS_OF = date(2026, 12, 7)
# Contract L1, written out here so a drifted constant cannot pass by agreeing
# with itself.
L1_KEYS = [
    "invoice_number", "customer_name", "status", "payment_state", "amount_owed",
    "days_past_due", "due_date", "issue_date", "total_amount", "amount_paid",
    "invoice_id", "contact_id", "reminder_count", "line_item_count", "is_test",
]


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

    async def contact(self, *, name: str | None = None, email: str | None = None,
                      phone: str | None = None) -> UUID:
        contact_id = uuid4()
        await self.pool.execute(
            "INSERT INTO contacts (id, full_name, email, phone) VALUES ($1, $2, $3, $4)",
            contact_id, name, email, phone,
        )
        return contact_id

    async def written(self) -> tuple[int, int]:
        return (
            await self.pool.fetchval("SELECT count(*) FROM invoices"),
            await self.pool.fetchval("SELECT count(*) FROM customer_services"),
        )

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
                id UUID PRIMARY KEY, full_name TEXT, email TEXT, phone TEXT,
                status TEXT NOT NULL DEFAULT 'active', business_context_id TEXT,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        for name in (
            "045_invoices.sql",
            "047_invoice_extra_fields.sql",
            "048_customer_services.sql",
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


def _query(**filters):
    return _live("atlas_brain.storage.repositories.invoice").InvoiceQuery(**filters)


async def _call(server, name: str, arguments: dict) -> dict:
    result = await server.mcp.call_tool(name, arguments)
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


async def _walk(server, name: str, arguments: dict) -> list[dict]:
    pages, cursor = [], None
    while True:
        page = await _call(server, name, {**arguments, **({"cursor": cursor} if cursor else {})})
        pages.append(page)
        cursor = page["next_cursor"]
        if cursor is None:
            return pages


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

    listed = {}
    after = None
    while True:
        page = await _repo().list_invoice_page(
            _query(include_test=True), limit=100, after=after, as_of=AS_OF
        )
        for row in page.rows:
            listed[UUID(row["invoice_id"])] = (
                row["payment_state"], row["amount_owed"], row["days_past_due"], row["is_test"]
            )
        if not page.has_more:
            break
        after = page.next_after
    assert listed == expected

    for invoice_id, facts in expected.items():
        record = await _repo().get_invoice_record(invoice_id=invoice_id, as_of=AS_OF)
        invoice = record.invoice
        assert record.as_of == AS_OF
        assert (
            invoice["payment_state"], invoice["amount_owed"], invoice["days_past_due"], invoice["is_test"]
        ) == facts, (invoice["status"], invoice["amount_paid"], invoice["due_date"], invoice["source"])
        # V3: amount_owed > 0 exactly when the invoice is unpaid or partial.
        assert (invoice["amount_owed"] > 0) == (invoice["payment_state"] in ("unpaid", "partial"))


# --- criterion 2: following next_cursor returns every row exactly once ----------


@pytest.mark.integration
@pytest.mark.parametrize("count", [0, 1, 3, 4, 5, 12])
async def test_list_paging_walk_returns_every_row_once(ledger, count):
    limit = 4
    same_instant = datetime(2026, 11, 1, tzinfo=timezone.utc)
    seeded = set()
    for n in range(count):
        # Half the rows share one created_at, so only the id tie-breaker orders them.
        created = same_instant if n % 2 else None
        seeded.add(str((await ledger.invoice(created_at=created))["id"]))

    for server in (invoicing_server, invoicing_readonly_server):
        pages = await _walk(server, "list_invoices", {"limit": limit})
        ids = [row["invoice_id"] for page in pages for row in page["invoices"]]
        assert len(ids) == len(set(ids)) and set(ids) == seeded
        assert sum(page["returned"] for page in pages) == count
        assert all(page["total_matching"] == count for page in pages)
        assert [page["has_more"] for page in pages] == [True] * (len(pages) - 1) + [False]
        assert all(page["returned"] == limit for page in pages[:-1])
        # has_more never promises a page that turns out empty.
        assert len(pages) == max(1, -(-count // limit))


class _WriteAfterCount:
    """Commits one more matching invoice right after the list's count runs."""

    def __init__(self, inner, write):
        self._inner = inner
        self._write = write

    async def fetchval(self, query, *args):
        value = await self._inner.fetchval(query, *args)
        if "count(*)" in query:
            await self._write()
        return value

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.mark.integration
async def test_list_count_and_page_share_one_snapshot(ledger):
    """The snapshot clause: a write between the count and the page must not
    make one response disagree with itself."""
    for _ in range(3):
        await ledger.invoice()
    database = _db()
    live = database._db_pool
    written = []

    async def write_once():
        if not written:
            written.append(await ledger.invoice())

    class _InterleavingPool(database.DatabasePool):
        @asynccontextmanager
        async def transaction(self):
            async with super().transaction() as conn:
                yield _WriteAfterCount(conn, write_once)

        async def fetchval(self, query, *args):
            return await _WriteAfterCount(super(), write_once).fetchval(query, *args)

    probe = _InterleavingPool()
    probe._pool = live._pool
    probe._initialized = True
    database._db_pool = probe
    try:
        page = await _call(invoicing_server, "list_invoices", {"limit": 100})
    finally:
        database._db_pool = live
    assert written, "the probe never ran; it must interleave with the list"
    assert page["returned"] == page["total_matching"] == 3
    after = await _call(invoicing_server, "list_invoices", {"limit": 100})
    assert after["returned"] == after["total_matching"] == 4


# --- criterion 3: every filter runs before the limit ------------------------------


@pytest.mark.integration
async def test_list_filters_apply_before_limit(ledger):
    base = datetime(2026, 11, 1, tzinfo=timezone.utc)
    # The ten newest rows match none of the probes below; matches sit past page one.
    for n in range(10):
        await ledger.invoice(status="paid", paid="100.00", context="ctx-other",
                             created_at=base + timedelta(hours=100 - n))
    oracle_context, oracle_open, oracle_test, oracle_keyword = 0, 0, 0, 0
    for n in range(14):
        status = ("sent", "partial", "overdue", "void")[n % 4]
        source = "test" if n % 5 == 0 else None
        seeded = await ledger.invoice(
            status=status, context="ctx-b" if n % 2 else "ctx-c", source=source,
            customer="Needle Co" if n % 3 == 0 else "Hay Co",
            issue=date(2026, 10, 1) + timedelta(days=n),
            created_at=base + timedelta(hours=50 - n),
        )
        hidden = seeded["source"] == "test"
        oracle_context += (n % 2 == 1) and not hidden
        oracle_open += (status != "void") and not hidden
        oracle_test += 1
        oracle_keyword += (n % 3 == 0) and date(2026, 10, 3) <= date(2026, 10, 1) + timedelta(days=n) <= date(2026, 10, 12) and not hidden

    probes = (
        ("list_invoices", {"business_context_id": "ctx-b"}, oracle_context),
        ("list_invoices", {"status": "open"}, oracle_open),
        ("list_invoices", {"include_test": True, "business_context_id": "ctx-b"}, 7),
        ("search_invoices", {"keyword": "needle", "from_date": "2026-10-03", "to_date": "2026-10-12"}, oracle_keyword),
    )
    for tool, filters, expected in probes:
        pages = await _walk(invoicing_server, tool, {**filters, "limit": 3})
        assert pages[0]["total_matching"] == expected, (tool, filters)
        assert sum(page["returned"] for page in pages) == expected, (tool, filters)
    everything = await _walk(invoicing_server, "list_invoices", {"include_test": True, "limit": 3})
    assert everything[0]["total_matching"] == 10 + oracle_test


# --- criterion 4 (lists): compact rows --------------------------------------------


@pytest.mark.integration
async def test_list_rows_are_compact(ledger):
    contact_id = await ledger.contact()
    await ledger.invoice(contact_id=contact_id, paid="40.00", due=AS_OF - timedelta(days=3), items=31)

    listed = await _call(invoicing_server, "list_invoices", {})
    (row,) = listed["invoices"]
    assert list(row) == L1_KEYS
    assert row["line_item_count"] == 31
    assert isinstance(row["amount_owed"], float) and isinstance(row["total_amount"], float)
    assert row["due_date"] == (AS_OF - timedelta(days=3)).isoformat()
    assert date.fromisoformat(listed["as_of"]) == date.today()


# --- criterion 5: the schema rejects what the tools cannot answer ----------------


@pytest.mark.parametrize("server", [invoicing_server, invoicing_readonly_server])
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("list_invoices", {"status": "unpaid"}),
        ("list_invoices", {"contact_id": "not-a-uuid"}),
        ("list_invoices", {"limit": 0}),
        ("list_invoices", {"limit": 101}),
        ("search_invoices", {"from_date": "11/01/2026"}),
        ("search_invoices", {"status": "unpaid"}),
        ("list_pending_drafts", {"contact_id": "not-a-uuid"}),
        ("list_pending_drafts", {"limit": 0}),
        ("list_pending_drafts", {"limit": 201}),
    ],
)
async def test_read_tool_schemas_reject_unanswerable_input(server, tool, arguments):
    with pytest.raises(ToolError):
        await server.mcp.call_tool(tool, arguments)


@pytest.mark.integration
async def test_read_tools_answer_bad_cursor_and_unknown_customer(ledger):
    for _ in range(3):
        await ledger.invoice()
    first = await _call(invoicing_server, "list_invoices", {"limit": 2})
    cursor = first["next_cursor"]
    for bad in (cursor[:-3] + "!!!", "not-a-cursor", cursor[::-1]):
        refused = await _call(invoicing_server, "list_invoices", {"limit": 2, "cursor": bad})
        assert refused["error_code"] == "invalid_argument" and refused["retryable"] is False
    other_query = await _call(invoicing_server, "list_invoices", {"limit": 2, "status": "open", "cursor": cursor})
    assert other_query["error_code"] == "invalid_argument"
    assert "different query" in other_query["error"]

    stranger = str(uuid4())
    for tool in ("list_invoices", "search_invoices", "list_pending_drafts"):
        refused = await _call(invoicing_server, tool, {"contact_id": stranger})
        assert refused == {
            "success": False,
            "error_code": "customer_not_found",
            "retryable": False,
            "error": "No customer has that contact_id.",
        }

    # Direct Python callers get the same admission, answered as invalid_argument.
    for arguments in ({"status": "unpaid"}, {"contact_id": "not-a-uuid"}, {"limit": 0}):
        direct = json.loads(await invoicing_server.list_invoices(**arguments))
        assert direct["error_code"] == "invalid_argument" and direct["retryable"] is False
    direct = json.loads(await invoicing_server.search_invoices(from_date="11/01/2026"))
    assert direct["error_code"] == "invalid_argument"
    for arguments in ({"contact_id": "not-a-uuid"}, {"limit": 0}, {"limit": 201}):
        direct = json.loads(await invoicing_server.list_pending_drafts(**arguments))
        assert direct["error_code"] == "invalid_argument" and direct["retryable"] is False


# --- criterion 6 (lists): test rows hidden unless asked for ----------------------


@pytest.mark.integration
async def test_test_rows_hidden_from_lists(ledger):
    real = await ledger.invoice()
    fixture = await ledger.invoice(source="test")

    for tool in ("list_invoices", "search_invoices"):
        default = await _call(invoicing_server, tool, {})
        assert [r["invoice_id"] for r in default["invoices"]] == [str(real["id"])]
        assert default["total_matching"] == 1
        shown = await _call(invoicing_server, tool, {"include_test": True})
        flags = {r["invoice_id"]: r["is_test"] for r in shown["invoices"]}
        assert flags == {str(fixture["id"]): True, str(real["id"]): False}


# --- criterion 6 (drafts): test drafts are listed, flagged ----------------------


@pytest.mark.integration
async def test_test_rows_hidden_from_lists_but_not_from_drafts(ledger):
    real_draft = await ledger.invoice(status="draft")
    test_draft = await ledger.invoice(status="draft", source="test")
    await ledger.invoice(status="sent", source="test")

    listed = await _call(invoicing_server, "list_invoices", {"status": "draft"})
    assert [r["invoice_id"] for r in listed["invoices"]] == [str(real_draft["id"])]

    for server in (invoicing_server, invoicing_readonly_server):
        drafts = await _call(server, "list_pending_drafts", {})
        flags = {d["invoice_id"]: d["is_test"] for d in drafts["drafts"]}
        assert flags == {str(real_draft["id"]): False, str(test_draft["id"]): True}
        assert drafts["returned"] == drafts["total_matching"] == 2 and drafts["has_more"] is False


@pytest.mark.integration
async def test_pending_drafts_report_more_than_the_page(ledger):
    contact_id = await ledger.contact()
    context_drafts, contact_drafts = set(), set()
    for n in range(5):
        seeded = await ledger.invoice(
            status="draft", context="ctx-d" if n % 2 else "ctx-e",
            contact_id=contact_id if n < 2 else None,
        )
        if n % 2:
            context_drafts.add(str(seeded["id"]))
        if n < 2:
            contact_drafts.add(str(seeded["id"]))
    page = await _call(invoicing_server, "list_pending_drafts", {"limit": 2})
    assert (page["returned"], page["total_matching"], page["has_more"]) == (2, 5, True)
    assert page["summary"]["total_drafts"] == 5
    scoped = await _call(invoicing_server, "list_pending_drafts", {"business_context_id": "ctx-d"})
    assert {d["invoice_id"] for d in scoped["drafts"]} == context_drafts
    assert scoped["total_matching"] == len(context_drafts)
    mine = await _call(invoicing_server, "list_pending_drafts", {"contact_id": str(contact_id)})
    assert {d["invoice_id"] for d in mine["drafts"]} == contact_drafts
    blocked = await _call(invoicing_server, "list_pending_drafts", {"only_blocked": True, "limit": 1})
    # Seeded drafts have no customer email, so every one is blocked (no_email).
    assert (blocked["returned"], blocked["total_matching"], blocked["has_more"]) == (1, 5, True)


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


# --- slice 2, part A: receivables_summary (contract S1 to S5) ----------------------

S1_KEYS = [
    "as_of", "total_owed", "total_overdue", "total_current", "open_invoice_count",
    "customer_count", "aging", "customers", "returned", "total_matching", "has_more",
    "next_cursor", "warnings",
]
S2_KEYS = [
    "contact_id", "customer_name", "other_names", "amount_owed", "amount_overdue",
    "open_invoice_count", "partially_paid_invoice_count", "oldest_due_date",
    "max_days_past_due",
]
AGING_KEYS = ["current", "days_1_30", "days_31_60", "days_61_90", "days_over_90"]


def _bucket(days: int) -> str:
    if days <= 0:
        return "current"
    if days <= 30:
        return "days_1_30"
    if days <= 60:
        return "days_31_60"
    if days <= 90:
        return "days_61_90"
    return "days_over_90"


async def _seed_summary_ledger(ledger) -> dict:
    """Seed several customers and return the summary an independent oracle expects.

    The tools read the server's current date, so every due date is relative
    to today.
    """
    today = date.today()
    alpha, beta, gamma, delta = sorted([await ledger.contact() for _ in range(4)], key=str)
    seeds = [
        # (contact, name, status, total, paid, days past due, source, issue offset)
        (alpha, "Alpha Dental", "sent", "300.00", "0", -5, None, 10),
        (alpha, "Alpha Dental Group", "overdue", "200.00", "50.00", 40, None, 60),
        (beta, "Beta Law", "overdue", "500.00", "0", 95, None, 120),
        # gamma and delta owe the same amount, so only the contact orders them.
        (gamma, "Gamma Realty", "partial", "250.00", "150.00", 0, None, 20),
        (delta, "Delta Bank", "sent", "100.00", "0", 1, None, 15),
        # A customer with no contact: both invoices share one exact name.
        (None, "Walk-in Office", "sent", "40.00", "0", 31, None, 45),
        (None, "Walk-in Office", "sent", "10.00", "0", -3, None, 5),
        # A second customer with no contact stays its own row.
        (None, "Corner Shop", "sent", "5.00", "0", 2, None, 8),
        # Not receivables: draft, void, paid, fully paid but still open, a test
        # fixture, and a status outside the vocabulary.
        (alpha, "Alpha Dental", "draft", "999.00", "0", 10, None, 1),
        (beta, "Beta Law", "void", "999.00", "0", 10, None, 1),
        (gamma, "Gamma Realty", "paid", "999.00", "999.00", 10, None, 1),
        (delta, "Delta Bank", "sent", "75.00", "75.00", 10, None, 1),
        (beta, "Beta Law", "overdue", "999.00", "0", 10, "test", 1),
        (gamma, "Gamma Realty", "disputed", "999.00", "0", 10, None, 1),
    ]
    groups: dict = {}
    aging = {key: Decimal(0) for key in AGING_KEYS}
    for contact, name, status, total, paid, days, source, issued in seeds:
        await ledger.invoice(
            status=status, total=total, paid=paid, due=today - timedelta(days=days),
            source=source, contact_id=contact, customer=name,
            issue=today - timedelta(days=issued),
        )
        owed = Decimal(total) - Decimal(paid)
        if status not in ("sent", "partial", "overdue") or owed <= 0 or source == "test":
            continue
        late = max(days, 0)
        group = groups.setdefault(
            (str(contact) if contact else "", "" if contact else name),
            {"contact_id": str(contact) if contact else None, "names": [], "owed": Decimal(0),
             "overdue": Decimal(0), "count": 0, "partial": 0, "oldest": None, "late": 0},
        )
        group["names"].append((today - timedelta(days=issued), name))
        group["owed"] += owed
        group["overdue"] += owed if late else 0
        group["count"] += 1
        group["partial"] += Decimal(paid) > 0
        due = today - timedelta(days=days)
        group["oldest"] = due if group["oldest"] is None else min(group["oldest"], due)
        group["late"] = max(group["late"], late)
        aging[_bucket(days)] += owed
    customers = []
    for key, group in sorted(groups.items(), key=lambda item: (-item[1]["owed"], item[0])):
        newest = max(group["names"])[1]
        customers.append({
            "contact_id": group["contact_id"], "customer_name": newest,
            "other_names": sorted({name for _, name in group["names"]} - {newest}),
            "amount_owed": float(group["owed"]), "amount_overdue": float(group["overdue"]),
            "open_invoice_count": group["count"],
            "partially_paid_invoice_count": group["partial"],
            "oldest_due_date": group["oldest"].isoformat(), "max_days_past_due": group["late"],
        })
    total = sum(aging.values())
    return {
        "as_of": today.isoformat(),
        "total_owed": float(total),
        "total_overdue": float(total - aging["current"]),
        "total_current": float(aging["current"]),
        "open_invoice_count": sum(group["count"] for group in groups.values()),
        "customer_count": len(groups),
        "aging": {key: float(value) for key, value in aging.items()},
        "customers": customers,
    }


async def _walk_summary(server, limit: int) -> list[dict]:
    return await _walk(server, "receivables_summary", {"limit": limit})


@pytest.mark.integration
async def test_receivables_summary_invariants(ledger):
    expected = await _seed_summary_ledger(ledger)
    assert expected["customer_count"] == 6 and expected["total_owed"] == 1205.0

    for server in (invoicing_server, invoicing_readonly_server):
        for limit in (1, 2, 50):
            pages = await _walk_summary(server, limit)
            assert len(pages) == -(-expected["customer_count"] // limit)
            customers = [row for page in pages for row in page["customers"]]
            assert customers == expected["customers"]
            for page in pages:
                assert list(page) == S1_KEYS
                assert all(list(row) == S2_KEYS for row in page["customers"])
                assert list(page["aging"]) == AGING_KEYS
                # Every page reports the totals over every receivable (S3).
                for key in ("as_of", "total_owed", "total_overdue", "total_current",
                            "open_invoice_count", "customer_count", "aging"):
                    assert page[key] == expected[key], key
                assert page["total_matching"] == page["customer_count"]
                assert page["returned"] == len(page["customers"])
                # S3 invariants, in exact decimal arithmetic.
                owed = Decimal(str(page["total_owed"]))
                assert owed == Decimal(str(page["total_current"])) + Decimal(str(page["total_overdue"]))
                assert owed == sum(Decimal(str(value)) for value in page["aging"].values())
                assert owed == sum(Decimal(str(row["amount_owed"])) for row in customers)
                # V2: the invoice with a status outside the vocabulary is named.
                assert page["warnings"] == [
                    "1 invoice(s) with an unrecognized status were left out of every total."
                ]
            assert [page["has_more"] for page in pages] == [True] * (len(pages) - 1) + [False]
            assert sum(page["returned"] for page in pages) == expected["customer_count"]

    await ledger.clear()
    empty = await _call(invoicing_server, "receivables_summary", {})
    assert empty["total_owed"] == 0 and empty["customers"] == [] and empty["warnings"] == []
    assert empty["customer_count"] == empty["total_matching"] == 0
    assert empty["has_more"] is False and empty["next_cursor"] is None


@pytest.mark.integration
async def test_summary_aging_bucket_boundaries(ledger):
    today = date.today()
    contact = await ledger.contact()
    # Powers of two, so every bucket total identifies exactly its invoices.
    amounts = {0: 1, 1: 2, 30: 4, 31: 8, 60: 16, 61: 32, 90: 64, 91: 128}
    for days, amount in amounts.items():
        await ledger.invoice(total=f"{amount}.00", due=today - timedelta(days=days), contact_id=contact)
    await ledger.invoice(total="256.00", due=today + timedelta(days=1), contact_id=contact)

    summary = await _call(invoicing_readonly_server, "receivables_summary", {})
    assert summary["aging"] == {
        "current": 1.0 + 256.0, "days_1_30": 2.0 + 4.0, "days_31_60": 8.0 + 16.0,
        "days_61_90": 32.0 + 64.0, "days_over_90": 128.0,
    }
    assert summary["total_current"] == 257.0 and summary["total_overdue"] == 254.0
    assert summary["customers"][0]["max_days_past_due"] == 91
    assert summary["customers"][0]["amount_overdue"] == 254.0


@pytest.mark.integration
async def test_summary_totals_and_page_share_one_snapshot(ledger):
    """A payment-sized write between the totals and the page must not make one
    response disagree with itself."""
    contact = await ledger.contact()
    await ledger.invoice(total="100.00", contact_id=contact)
    database = _db()
    live = database._db_pool
    written = []

    async def write_once():
        if not written:
            written.append(await ledger.invoice(total="900.00", contact_id=await ledger.contact()))

    class _WriteAfterTotals:
        def __init__(self, inner):
            self._inner = inner

        async def fetchrow(self, query, *args):
            row = await self._inner.fetchrow(query, *args)
            if "total_owed" in query:
                await write_once()
            return row

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _InterleavingPool(database.DatabasePool):
        @asynccontextmanager
        async def transaction(self):
            async with super().transaction() as conn:
                yield _WriteAfterTotals(conn)

        async def fetchrow(self, query, *args):
            return await _WriteAfterTotals(super()).fetchrow(query, *args)

    probe = _InterleavingPool()
    probe._pool = live._pool
    probe._initialized = True
    database._db_pool = probe
    try:
        summary = await _call(invoicing_server, "receivables_summary", {})
    finally:
        database._db_pool = live
    assert written, "the probe never ran; it must interleave with the summary"
    assert summary["total_owed"] == 100.0 and summary["customer_count"] == 1
    assert [row["amount_owed"] for row in summary["customers"]] == [100.0]
    after = await _call(invoicing_server, "receivables_summary", {})
    assert after["total_owed"] == 1000.0 and after["customer_count"] == 2


def test_summary_cursor_admission_closes_the_class():
    """Oracle (S4): a summary cursor is admitted only as base64url (padding
    optional) of {v: 1, k: "receivables_summary", f: the fingerprint, key:
    [a positive decimal in canonical text, a canonical UUID or "", a name that
    is "" unless the UUID is]}, and then yields exactly that position."""
    fingerprint = invoicing_server._query_fingerprint("receivables_summary", {})
    other = invoicing_server._query_fingerprint("invoices", {})
    contact = str(UUID(int=0xABCDEF))
    values = {
        True: (
            ["150.00", contact, ""],
            ["0.01", "", "Walk-in Office"],
            ["99999.99", "", ""],
        ),
        False: (
            ["0.00", contact, ""], ["-5.00", contact, ""], ["NaN", contact, ""],
            ["Infinity", contact, ""], ["1e2", contact, ""], ["abc", contact, ""],
            ["150.00", contact.upper(), ""], ["150.00", "not-a-uuid", ""],
            ["150.00", contact, "Named Too"], [150, contact, ""],
            ["150.00", None, ""], ["150.00", contact, None],
            ["150.00", contact], ["150.00", contact, "", "extra"],
            "position", None,
        ),
    }
    families = {
        "summary": ("receivables_summary", fingerprint),
        "invoice_kind": ("invoices", fingerprint),
        "other_query": ("receivables_summary", other),
    }
    containers = {
        "base64url": lambda payload: _cursor_text(payload, padding=False),
        "base64url_padded": lambda payload: _cursor_text(payload, padding=True),
        "raw_json": lambda payload: json.dumps(payload),
        "truncated": lambda payload: _cursor_text(payload, padding=False)[:-4],
    }
    mismatches = []
    for (well_formed, keys), (family, (kind, bound)), (container, render) in itertools.product(
        values.items(), families.items(), containers.items()
    ):
        for key in keys:
            payload = {"v": 1, "k": kind, "f": bound, "key": key}
            expected = None
            if well_formed and family == "summary" and container.startswith("base64url"):
                expected = (Decimal(key[0]), key[1], key[2])
            try:
                observed = invoicing_server._summary_cursor_position(render(payload), fingerprint)
            except invoicing_server._InvalidCursor:
                observed = None
            if observed != expected:
                mismatches.append((family, container, repr(key), observed))
    assert mismatches == []


@pytest.mark.integration
async def test_summary_refuses_a_foreign_cursor(ledger):
    for _ in range(3):
        await ledger.invoice(contact_id=await ledger.contact())
    invoices = await _call(invoicing_server, "list_invoices", {"limit": 1})
    for server in (invoicing_server, invoicing_readonly_server):
        refused = await _call(server, "receivables_summary", {"cursor": invoices["next_cursor"]})
        assert refused["error_code"] == "invalid_argument" and "customers" not in refused
        for limit in (0, 201, True):
            with pytest.raises(ToolError):
                await server.mcp.call_tool("receivables_summary", {"limit": limit})
    direct = json.loads(await invoicing_server.receivables_summary(limit=0))
    assert direct["error_code"] == "invalid_argument"


# --- slice 2, part B: balances agree, and customer lookup never guesses ------------


@pytest.mark.integration
async def test_balances_agree_across_tools(ledger):
    """Criterion 8 (S6): one customer's balance is the same figure everywhere."""
    expected = await _seed_summary_ledger(ledger)
    with_contact = [row for row in expected["customers"] if row["contact_id"]]
    assert len(with_contact) == 4
    for server in (invoicing_server, invoicing_readonly_server):
        summary = await _call(server, "receivables_summary", {})
        by_contact = {row["contact_id"]: row for row in summary["customers"]}
        for row in with_contact:
            contact_id = row["contact_id"]
            answer = await _call(server, "customer_balance", {"contact_id": contact_id})
            balance = answer["balance"]
            history = await _call(server, "payment_history", {"contact_id": contact_id})
            pages = await _walk(server, "search_invoices", {"contact_id": contact_id, "status": "open"})
            listed = sum(
                Decimal(str(invoice["amount_owed"])) for page in pages for invoice in page["invoices"]
            )
            assert (
                balance["outstanding_balance"]
                == history["behavior"]["outstanding_balance"]
                == by_contact[contact_id]["amount_owed"]
                == row["amount_owed"]
                == float(listed)
            ), contact_id
            assert answer["as_of"] == expected["as_of"]
            assert balance["amount_overdue"] == row["amount_overdue"]
            assert balance["open_invoice_count"] == row["open_invoice_count"]
            assert balance["max_days_past_due"] == row["max_days_past_due"]
            # The existing fields keep their names.
            assert {"contact_id", "total_invoiced", "total_paid"} <= set(balance)


@pytest.mark.integration
async def test_balance_aggregates_leave_out_test_fixtures(ledger):
    contact = await ledger.contact()
    await ledger.invoice(total="100.00", paid="25.00", status="partial", contact_id=contact,
                         due=date.today() + timedelta(days=30))
    await ledger.invoice(total="70.00", paid="70.00", status="paid", contact_id=contact)
    # Overpaid but still open: its credit is not subtracted from what is owed.
    await ledger.invoice(total="50.00", paid="80.00", status="sent", contact_id=contact)
    await ledger.invoice(total="900.00", status="overdue", contact_id=contact, source="test",
                         due=date.today() - timedelta(days=50))
    await ledger.invoice(total="800.00", status="void", contact_id=contact)
    await ledger.invoice(total="700.00", status="draft", contact_id=contact)

    balance = (await _call(invoicing_server, "customer_balance", {"contact_id": str(contact)}))["balance"]
    assert balance == {
        "contact_id": str(contact), "total_invoiced": 220.0, "total_paid": 175.0,
        "outstanding_balance": 75.0, "amount_overdue": 0.0, "open_invoice_count": 1,
        "max_days_past_due": 0,
    }
    behavior = (await _call(invoicing_server, "payment_history", {"contact_id": str(contact)}))["behavior"]
    assert behavior["total_invoices"] == 3 and behavior["outstanding_balance"] == 75.0

    nobody = await ledger.contact()
    empty = (await _call(invoicing_server, "customer_balance", {"contact_id": str(nobody)}))["balance"]
    assert empty["outstanding_balance"] == 0 and empty["open_invoice_count"] == 0
    assert empty["max_days_past_due"] == 0


_INVOICE_LINES = [{"description": "Cleaning", "quantity": 1, "unit_price": 100}]


def _lookup_calls(identifier: dict) -> dict:
    """Each customer-resolving tool, called with one identifier."""
    create_identifier = {
        {"email": "customer_email", "phone": "customer_phone"}.get(key, key): value
        for key, value in identifier.items()
    }
    return {
        "customer_balance": identifier,
        "payment_history": identifier,
        "create_invoice": {"customer_name": "Probe", "line_items": _INVOICE_LINES, **create_identifier},
        "create_service": {"service_name": "Weekly", "rate": 50.0, "calendar_keyword": "probe", **identifier},
    }


def test_customer_resolving_tools_are_the_four_the_contract_names():
    """Closure: the callers of _resolve_contact_id, derived from the source."""
    tree = ast.parse((ROOT / "atlas_brain/mcp/invoicing_server.py").read_text(encoding="utf-8"))
    callers = {
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.AsyncFunctionDef)
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "_resolve_contact_id"
    }
    assert callers == set(_lookup_calls({}))
    # No tool looks a customer up by phone or email any other way.
    direct = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "search_contacts"
    ]
    assert len(direct) == 1


@pytest.mark.integration
async def test_ambiguous_customer_is_refused(ledger):
    """Criterion 10 (C1)."""
    first = await ledger.contact(name="Shared One", email="shared@example.test", phone="6185550101")
    second = await ledger.contact(name="Shared Two", email="Shared@Example.test", phone="6185550102")
    only = await ledger.contact(name="Only One", email="only@example.test", phone="6185550199")
    await ledger.invoice(contact_id=only, total="60.00")
    before = await ledger.written()

    for tool, arguments in _lookup_calls({"email": "shared@example.test"}).items():
        answer = await _call(invoicing_server, tool, arguments)
        assert answer["found"] is False and answer["error_code"] == "ambiguous_customer", tool
        assert answer["retryable"] is False and answer["candidates_truncated"] is False
        assert answer["error"] == "More than one customer matches; call again with contact_id."
        assert sorted(answer["candidates"], key=lambda c: c["name"]) == [
            {"contact_id": str(first), "name": "Shared One",
             "email": "shared@example.test", "phone": "6185550101"},
            {"contact_id": str(second), "name": "Shared Two",
             "email": "Shared@Example.test", "phone": "6185550102"},
        ]
    assert await ledger.written() == before, "an ambiguous customer writes nothing"
    for tool in ("customer_balance", "payment_history"):
        answer = await _call(invoicing_readonly_server, tool, {"email": "shared@example.test"})
        assert answer["error_code"] == "ambiguous_customer"

    # One match resolves, by email and by phone, and the chosen contact_id works.
    assert (await _call(invoicing_server, "customer_balance", {"email": "ONLY@example.test"}))[
        "balance"]["outstanding_balance"] == 60.0
    assert (await _call(invoicing_server, "customer_balance", {"phone": "618-555-0199"}))[
        "balance"]["contact_id"] == str(only)
    chosen = await _call(invoicing_server, "customer_balance", {"contact_id": str(second)})
    assert chosen["found"] is True and chosen["balance"]["contact_id"] == str(second)
    created = await _call(invoicing_server, "create_invoice", {
        "customer_name": "Probe", "line_items": _INVOICE_LINES, "customer_email": "only@example.test",
    })
    assert created["success"] is True and created["invoice"]["contact_id"] == str(only)

    # More matches than are listed says so.
    for n in range(11):
        await ledger.contact(name=f"Crowd {n:02d}", email="crowd@example.test")
    crowd = await _call(invoicing_server, "customer_balance", {"email": "crowd@example.test"})
    assert len(crowd["candidates"]) == 10 and crowd["candidates_truncated"] is True


@pytest.mark.integration
async def test_unknown_contact_id_is_not_found(ledger):
    """Criterion 11 (C2)."""
    known = await ledger.contact(name="Known", email="known@example.test")
    before = await ledger.written()
    for contact_id in (str(uuid4()), "not-a-uuid"):
        # A phone or email beside the contact_id never replaces it.
        for extra in ({}, {"email": "known@example.test"}):
            for tool, arguments in _lookup_calls({"contact_id": contact_id, **extra}).items():
                answer = await _call(invoicing_server, tool, arguments)
                assert answer["error_code"] == "customer_not_found", (tool, contact_id, extra)
                assert answer.get("found", False) is False and answer.get("success", False) is False
                assert "balance" not in answer and "behavior" not in answer
    assert await ledger.written() == before, "an unknown contact_id writes nothing"

    for tool in ("customer_balance", "payment_history"):
        for server in (invoicing_server, invoicing_readonly_server):
            nothing = await _call(server, tool, {})
            assert nothing["error_code"] == "invalid_argument" and nothing["retryable"] is False
        missing = await _call(invoicing_server, tool, {"email": "nobody@example.test"})
        assert missing == {"found": False, "error": "Customer not found", "error_code": "customer_not_found"}
        found = await _call(invoicing_server, tool, {"contact_id": str(known).upper()})
        assert found["found"] is True

    # A phone or email that matches nobody still creates the invoice without a
    # contact (unchanged), and a known contact_id creates it with one.
    loose = await _call(invoicing_server, "create_invoice", {
        "customer_name": "Probe", "line_items": _INVOICE_LINES, "customer_email": "nobody@example.test",
    })
    assert loose["success"] is True and loose["invoice"]["contact_id"] is None
    bound = await _call(invoicing_server, "create_invoice", {
        "customer_name": "Probe", "line_items": _INVOICE_LINES, "contact_id": str(known),
    })
    assert bound["success"] is True and bound["invoice"]["contact_id"] == str(known)
    service = await _call(invoicing_server, "create_service", {
        "service_name": "Weekly", "rate": 50.0, "calendar_keyword": "probe", "contact_id": str(known),
    })
    assert service["success"] is True
    refused = await _call(invoicing_server, "create_service", {
        "service_name": "Weekly", "rate": 50.0, "calendar_keyword": "probe",
    })
    assert refused["success"] is False and refused["error_code"] == "customer_not_found"


# --- criteria 13 and 14: one registration, and descriptions that route ------------


def _published(server) -> dict:
    return {tool.name: tool for tool in server.mcp._tool_manager.list_tools()}


def test_shared_read_tools_have_one_registration():
    """Criterion 13. The shared names are derived, so a tool added later is
    covered; the pinned sets only stop the derivation from going empty."""
    write = _published(invoicing_server)
    pinned = {
        invoicing_readonly_server: set(_published(invoicing_readonly_server)),
        invoicing_draft_writer_server: {"get_invoice", "list_pending_drafts"},
    }
    for server, expected in pinned.items():
        other = _published(server)
        shared = set(write) & set(other)
        assert shared >= expected and len(expected) >= 2, server.__name__
        for name in sorted(shared):
            assert other[name].fn is write[name].fn, name
            assert other[name].parameters == write[name].parameters, name
            assert other[name].description == write[name].description, name


# Contract D2, written out here: the phrase each read tool's description must
# carry so a model picks the right tool and reads its result correctly.
D2_PHRASES = {
    "receivables_summary": (
        "For any question about what is owed, call this first.",
        "Do not add up invoice lists yourself.",
        "has_more",
    ),
    "search_invoices": ("Use for keyword or date range", "sum amount_owed", "has_more", "get_invoice"),
    "list_invoices": (
        "Same query as search_invoices without the keyword and date-range filters",
        "sum amount_owed",
        "has_more",
        "get_invoice",
    ),
    "get_invoice": ("Use this for line items and payments",),
    "list_pending_drafts": ("Drafts are not owed yet", "has_more"),
    "customer_balance": ("receivables_summary",),
    "payment_history": ("customer_balance", "receivables_summary"),
    "list_services": (
        "not invoices",
        "last_invoiced_at",
        "next_invoice_date",
        "first day of the current month",
        "never move backward",
    ),
    "get_service": ("get_invoice", "list_services"),
}
D3_RULE = (
    "For any question about what is owed, call receivables_summary first. "
    "Do not add up invoice lists yourself."
)


def test_read_tool_descriptions_route():
    """Criterion 14. Read through the published tool, where a client sees it."""
    readonly = _published(invoicing_readonly_server)
    assert set(D2_PHRASES) == set(readonly)
    for server in (invoicing_server, invoicing_readonly_server):
        published = _published(server)
        for name, phrases in D2_PHRASES.items():
            description = " ".join(published[name].description.split())
            for phrase in phrases:
                assert phrase in description, (server.__name__, name, phrase)
        assert D3_RULE in server.mcp.instructions, server.__name__


def test_list_services_no_longer_says_a_rerun_cannot_repair():
    """Criterion 18, amended with W3: a rerun records the month for the run's
    own invoice, so neither server may still say it does not."""
    for server in (invoicing_server, invoicing_readonly_server):
        description = " ".join(_published(server)["list_services"].description.split())
        assert "rerun does not repair" not in description, server.__name__
        assert "a rerun of that month" in description, server.__name__


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _strings(node):
    """Every string in a dumped object: keys and values, at any depth."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(key)
            yield from _strings(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _strings(value)


async def _published_surface(server) -> list[tuple[str, str]]:
    """What a client reads from a server, labelled by where it reads it: the
    instructions, and every string in each tool, prompt, resource and
    resource template FastMCP lists."""
    mcp = server.mcp
    surface = [("instructions", mcp.instructions or "")]
    listed = (
        ("tool", await mcp.list_tools()),
        ("prompt", await mcp.list_prompts()),
        ("resource", await mcp.list_resources()),
        ("resource template", await mcp.list_resource_templates()),
    )
    for kind, items in listed:
        for item in items:
            dumped = item.model_dump(mode="json")
            label = f"{kind} {dumped.get('name') or dumped.get('uri')}"
            surface.extend((label, text) for text in _strings(dumped))
    return surface


def _mentions(surface: list[tuple[str, str]], tools: set[str]) -> set[tuple[str, str]]:
    """Each (where, tool) a surface names. A name inside a longer identifier
    is not a mention: texts split into whole identifiers."""
    return {
        (where, name)
        for where, text in surface
        for name in set(_IDENTIFIER.findall(text)) & tools
    }


async def test_published_text_names_only_its_own_tools():
    """Criterion 17 (D4, A1). A tool name in anything a server publishes is a
    tool that server registers. The names checked are the three servers'
    tools, derived here, so a tool added later is covered."""
    servers = (invoicing_server, invoicing_readonly_server, invoicing_draft_writer_server)
    registered = {server: {tool.name for tool in await server.mcp.list_tools()} for server in servers}
    every_tool = set().union(*registered.values())
    assert all(registered.values())

    def foreign(server, surface):
        return sorted(
            (where, name) for where, name in _mentions(surface, every_tool)
            if name not in registered[server]
        )

    surfaces = {server: await _published_surface(server) for server in servers}
    assert [(server.__name__, foreign(server, surfaces[server])) for server in servers] == [
        (server.__name__, []) for server in servers
    ]

    # Positive control: the scan sees one tool naming another. Both servers
    # that publish receivables_summary register list_pending_drafts.
    for server in (invoicing_server, invoicing_readonly_server):
        assert ("tool receivables_summary", "list_pending_drafts") in _mentions(
            surfaces[server], every_tool
        )

    # Near-miss control, on the same path: the read-only server does not
    # register approve_and_send. Its bare name is a violation there; inside
    # a longer identifier it is not a mention.
    readonly = invoicing_readonly_server
    assert "approve_and_send" not in registered[readonly]
    assert foreign(readonly, [("probe", "then call approve_and_send.")]) == [
        ("probe", "approve_and_send")
    ]
    assert foreign(readonly, [("probe", "approve_and_send_extra or reapprove_and_send")]) == []


# --- guard class closure: argument and cursor admission ----------------------------
# docs/GUARD_CLASS_CLOSURE.md requirement 3: inputs generated from the grammar,
# checked against an oracle derived from the contract (V1, L2, L5), not from
# the server.

# Each argument's tokens: True lists what must reach the tool, False what both
# entry paths must refuse.
ARGUMENT_TOKENS = {
    "status": {
        True: ("draft", "sent", "partial", "overdue", "paid", "void", "open", None),
        False: ("unpaid", "Open", " open", "open ", "", "paid,void", 3, True),
    },
    "contact_id": {
        True: (str(UUID(int=7)), str(UUID(int=7)).upper(), None),
        False: ("not-a-uuid", "", str(UUID(int=7))[:-1], 7, True),
    },
    "limit": {
        True: (1, 2, 25, 99, 100, "25", 25.0),
        False: (0, -1, 101, 10**6, None, 2.5, "ten", True, False),
    },
    "include_test": {
        True: (True, False, "true", "false"),
        False: ("maybe", None, 2),
    },
    "from_date": {
        # date and datetime objects reach the tool only from a direct Python call.
        True: ("2026-10-03", "2024-02-29", date(2026, 10, 3), None),
        False: (
            "11/01/2026", "2026-13-01", "2026-02-30", "2026-W40-6", "20261003",
            "2026-10-03T00:00:00", "yesterday", "", 1700000000, True,
            datetime(2026, 10, 3, 9, 30), datetime(2026, 10, 3),
        ),
    },
}
ARGUMENT_TOKENS["draft_limit"] = {
    True: (1, 25, 100, 101, 199, 200, "150"),
    False: (0, -1, 201, 10**6, None, 2.5, "ten", True, False),
}

# Containers: only the bare value can be an argument; every wrapped form is refused.
ARGUMENT_CONTAINERS = {
    "scalar": lambda value: value,
    "list": lambda value: [value],
    "object": lambda value: {"value": value},
    "json_list_text": lambda value: json.dumps([value], default=str),
}

# Families: each read tool, its arguments, and the grammar each argument follows.
TOOL_FAMILIES = {
    "list_invoices": {
        "status": "status", "contact_id": "contact_id", "limit": "limit",
        "include_test": "include_test",
    },
    "search_invoices": {
        "status": "status", "contact_id": "contact_id", "limit": "limit",
        "include_test": "include_test", "from_date": "from_date", "to_date": "from_date",
    },
    "list_pending_drafts": {
        "contact_id": "contact_id", "limit": "draft_limit", "only_blocked": "include_test",
    },
    # S4: the summary's limit follows the same 1-to-200 grammar as the drafts'.
    "receivables_summary": {"limit": "draft_limit"},
}
SERVERS = (invoicing_server, invoicing_readonly_server, invoicing_draft_writer_server)


def _mcp_boundary_admits(server, tool_name: str, arguments: dict) -> bool:
    # Exactly what FastMCP runs before a tool: pre-parse JSON text, then the
    # tool's argument model.
    meta = server.mcp._tool_manager.get_tool(tool_name).fn_metadata
    try:
        meta.arg_model.model_validate(meta.pre_parse_json(arguments))
    except ValidationError:
        return False
    return True


def _direct_call_admits(tool_name: str, arguments: dict) -> bool:
    _, error = invoicing_server._admit_arguments(getattr(invoicing_server, tool_name), arguments)
    return error is None


def test_argument_admission_closes_the_class():
    cases = [
        (tool, argument, admitted, token)
        for tool, arguments in TOOL_FAMILIES.items()
        for argument, grammar in arguments.items()
        for admitted, tokens in ARGUMENT_TOKENS[grammar].items()
        for token in tokens
    ]
    mismatches = []
    for (tool, argument, admitted, token), (container, wrap), server in itertools.product(
        cases, ARGUMENT_CONTAINERS.items(), SERVERS
    ):
        if tool not in server.mcp._tool_manager._tools:
            continue  # this server does not publish the tool
        expected = admitted and container == "scalar"
        arguments = {argument: wrap(token)}
        for path, verdict in (
            ("mcp", _mcp_boundary_admits(server, tool, arguments)),
            ("direct", _direct_call_admits(tool, arguments)),
        ):
            if verdict != expected:
                mismatches.append((server.mcp.name, tool, argument, repr(token), container, path, verdict))
    assert len(cases) > 100
    assert mismatches == []


def _cursor_text(payload, *, padding: bool) -> str:
    text = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    return text if padding else text.rstrip("=")


def test_cursor_admission_closes_the_class():
    """Oracle: a cursor is admitted only as base64url (padding optional) of
    {v: 1, k: "invoices", f: this query's fingerprint, key: [a timezone-aware
    ISO timestamp, a UUID]}, and then yields exactly that position."""
    created = datetime(2026, 11, 1, 12, 30, tzinfo=timezone.utc)
    invoice_id = UUID(int=42)
    query_a = invoicing_server._query_fingerprint("invoices", {"status": None})
    query_b = invoicing_server._query_fingerprint("invoices", {"status": "open"})
    good = {"v": 1, "k": "invoices", "f": query_a, "key": [created.isoformat(), str(invoice_id)]}
    field_tokens = {
        "v": (2, 0, "1", 1.5, True, None),
        "k": ("customers", "", None, ["invoices"]),
        "f": ("", None, query_a.upper(), "0" * 16),
        "key": (
            [created.replace(tzinfo=None).isoformat(), str(invoice_id)],
            [created.date().isoformat(), str(invoice_id)],
            [created.isoformat()],
            [created.isoformat(), str(invoice_id), "extra"],
            [str(invoice_id), created.isoformat()],
            ["not-a-date", str(invoice_id)],
            [created.isoformat(), "not-a-uuid"],
            [created.isoformat(), 42],
            "position",
            None,
            {"created_at": created.isoformat()},
        ),
    }
    payloads = [(True, good)] + [
        (False, {**good, field: token}) for field, tokens in field_tokens.items() for token in tokens
    ]
    cursor_containers = {
        "base64url": lambda payload: _cursor_text(payload, padding=False),
        "base64url_padded": lambda payload: _cursor_text(payload, padding=True),
        "space_prefixed": lambda payload: " " + _cursor_text(payload, padding=False),
        "json_quoted": lambda payload: json.dumps(_cursor_text(payload, padding=False)),
        "raw_json": lambda payload: json.dumps(payload),
        "truncated": lambda payload: _cursor_text(payload, padding=False)[:-4],
    }
    mismatches = []
    for (well_formed, payload), (container, render), fingerprint in itertools.product(
        payloads, cursor_containers.items(), (query_a, query_b)
    ):
        expected = (
            (created, invoice_id)
            if well_formed and container.startswith("base64url") and fingerprint == query_a
            else None
        )
        try:
            observed = invoicing_server._cursor_position(render(payload), fingerprint)
        except invoicing_server._InvalidCursor:
            observed = None
        if observed != expected:
            mismatches.append((container, repr(payload)[:80], fingerprint == query_a, observed))
    assert mismatches == []
    # The server's own issued form is one of the admitted representations.
    issued = invoicing_server._encode_cursor("invoices", query_a, good["key"])
    assert invoicing_server._cursor_position(issued, query_a) == (created, invoice_id)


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
