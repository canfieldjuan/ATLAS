"""create_invoice / update_invoice: which line_items the invoicing MCP admits.

The tools used to declare line_items as JSON text. An MCP client that sent the
array itself was rejected before the tool ran, and JSON that was not a list of
objects reached the repository and came back as "Internal error". Line-item
edits therefore bypassed the MCP entirely.

Nothing is replaced with a fake. The first half needs no database: it reads
the published schema, exercises the admission function itself, and drives
rejected input through the real tools, which must fail with the admission error
before any repository access (with no database configured, a call that got as
far as the repository could only fail as "Internal error"). The second half is
marked integration and runs the real tools against the real InvoiceRepository
on a throwaway schema inside the Postgres named by
ATLAS_RECEIVABLES_TEST_DATABASE_URL (the same database and pattern as
test_invoicing_approve_and_send_selection.py), proving what admitted lines are
stored as and that rejected ones change nothing.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from atlas_brain.mcp import invoicing_draft_writer_server as draft_writer
from atlas_brain.mcp import invoicing_server

LINES = [
    {"date": "11/02/2026", "description": "Office Cleaning", "quantity": 1, "unit_price": 97, "kind": "visit"},
    {"date": "11/03/2026", "description": "Office Cleaning", "quantity": "2", "unit_price": "97.00"},
    {"description": "Supplies", "unit_price": 12.5},
]
# What the admission hands the repository: numbers as float, unrecognized keys
# kept, and an omitted quantity left omitted so the repository's default applies.
ADMITTED = [
    {"date": "11/02/2026", "description": "Office Cleaning", "quantity": 1.0, "unit_price": 97.0, "kind": "visit"},
    {"date": "11/03/2026", "description": "Office Cleaning", "quantity": 2.0, "unit_price": 97.0},
    {"description": "Supplies", "unit_price": 12.5},
]


async def _via_mcp(tool: str, arguments: dict, server=invoicing_server) -> dict:
    """Call the published tool as an MCP client would; a boundary rejection is
    reported as success false so both rejection shapes compare alike."""
    try:
        result = await server.mcp.call_tool(tool, arguments)
    except ToolError as exc:
        return {"success": False, "error": str(exc)}
    content = result[0] if isinstance(result, tuple) else result
    (block,) = content
    return json.loads(block.text)


async def _direct(tool: str, arguments: dict) -> dict:
    return json.loads(await getattr(invoicing_server, tool)(**arguments))


def _args(tool: str, line_items) -> dict:
    if tool == "create_invoice":
        return {"customer_name": "Brookstone Test", "line_items": line_items}
    return {"invoice_id": "INV-2026-Nov-0001", "line_items": line_items}


def _assert_admission_rejected(result: dict) -> None:
    assert result["success"] is False
    assert "line_items" in result["error"]
    assert result["error"] != "Internal error"


# --- the published schema ------------------------------------------------------------


@pytest.mark.parametrize(
    "server, tool",
    [
        (invoicing_server, "create_invoice"),
        (invoicing_server, "update_invoice"),
        (draft_writer, "create_draft_invoice"),
        (draft_writer, "update_draft_invoice"),
    ],
)
async def test_line_items_schema_is_an_array_of_objects(server, tool):
    tools = {t.name: t for t in await server.mcp.list_tools()}
    schema = tools[tool].inputSchema
    branches = schema["properties"]["line_items"]["anyOf"]
    (array,) = [b for b in branches if b.get("type") == "array"]
    assert array["maxItems"] == invoicing_server.MAX_INVOICE_LINE_ITEMS == 100
    item = schema["$defs"][array["items"]["$ref"].rsplit("/", 1)[-1]]
    assert {"description", "quantity", "unit_price", "date"} <= set(item["properties"])
    assert item.get("additionalProperties") is True
    assert ("line_items" in schema.get("required", [])) is tool.startswith("create")


# --- the admission function ------------------------------------------------------------


@pytest.mark.parametrize("line_items", [LINES, json.dumps(LINES)], ids=["array", "json-text"])
def test_admission_returns_plain_dicts(line_items):
    items, error = invoicing_server._admit_line_items(line_items)

    assert error is None
    assert items == ADMITTED
    assert all(type(line) is dict for line in items)


@pytest.mark.parametrize(
    "line_items, admitted",
    [
        (
            [{"description": "Credit for duplicate payment", "quantity": 1, "unit_price": -175.23}],
            [{"description": "Credit for duplicate payment", "quantity": 1.0, "unit_price": -175.23}],
        ),
        (
            [{"description": f"Visit {n}", "quantity": 1, "unit_price": 10} for n in range(100)],
            [{"description": f"Visit {n}", "quantity": 1.0, "unit_price": 10.0} for n in range(100)],
        ),
        ([], []),
    ],
    ids=["negative-credit", "max-100", "empty"],
)
def test_boundary_values_admitted(line_items, admitted):
    assert invoicing_server._admit_line_items(line_items) == (admitted, None)
    assert invoicing_server._admit_line_items(json.dumps(line_items)) == (admitted, None)


@pytest.mark.parametrize("line_items", [None, "json-text"], ids=["array", "json-text"])
@pytest.mark.parametrize("key", ["quantity", "unit_price"])
def test_float_range_boundary(key, line_items):
    # The largest finite float is admitted exactly; the next decimal step past
    # it is rejected rather than stored as infinity. Whether totals built from
    # such values fit the invoice columns is the repository's (issue 2556).
    def admit(text):
        lines = [{**_OK, key: text}]
        return invoicing_server._admit_line_items(json.dumps(lines) if line_items else lines)

    items, error = admit("1.7976931348623157e308")
    assert error is None and items[0][key] == 1.7976931348623157e308
    items, error = admit("1.7976931348623159e308")
    assert items is None and "too large" in error


# --- rejected input ------------------------------------------------------------------

_OK = {"description": "Office Cleaning", "quantity": 1, "unit_price": 97}

# Values that are not valid line items however they are transported.
REJECTED_VALUES = {
    "item-not-object": [_OK, "oops"],
    "quantity-bool": [{**_OK, "quantity": True}],
    "quantity-null": [{**_OK, "quantity": None}],
    "price-text": [{**_OK, "unit_price": "abc"}],
    "price-empty-text": [{**_OK, "unit_price": ""}],
    "quantity-nan": [{**_OK, "quantity": float("nan")}],
    "price-infinity": [{**_OK, "unit_price": float("inf")}],
    "description-number": [{**_OK, "description": 5}],
    "top-level-object": {"description": "Office Cleaning", "quantity": 1, "unit_price": 97},
    "too-many": [_OK] * 101,
}
# Text that cannot be a line-item array.
REJECTED_TEXT = {
    "double-encoded": json.dumps(json.dumps([_OK])),
    "invalid-json": '[{"description": "Office Cleaning"',
    "json-number": "42",
}

REJECTED_CASES = (
    [(f"{name}-as-value", value) for name, value in REJECTED_VALUES.items()]
    + [(f"{name}-as-json", json.dumps(value)) for name, value in REJECTED_VALUES.items()]
    + list(REJECTED_TEXT.items())
)


@pytest.mark.parametrize("line_items", [c[1] for c in REJECTED_CASES], ids=[c[0] for c in REJECTED_CASES])
def test_admission_rejects(line_items):
    items, error = invoicing_server._admit_line_items(line_items)

    assert items is None
    assert error.startswith("Invalid line_items")


@pytest.mark.parametrize("tool", ["update_invoice", "create_invoice"])
@pytest.mark.parametrize("path", ["mcp", "direct"])
@pytest.mark.parametrize("line_items", [c[1] for c in REJECTED_CASES], ids=[c[0] for c in REJECTED_CASES])
async def test_rejected_line_items_stop_before_the_repository(tool, path, line_items):
    caller = _via_mcp if path == "mcp" else _direct

    _assert_admission_rejected(await caller(tool, _args(tool, line_items)))


# --- generated admission matrix -----------------------------------------------------
#
# Grammar axes: field keys x value families x transport containers. The verdict
# for every generated line comes from _spec_oracle, which restates the line-item
# spec (numbers are numbers or numeric text that fit a finite float, the type
# they are stored as; description and date are text or null) without calling
# the code under test. The same axes run
# end-to-end through the real tools and repository below.

VALUE_FAMILIES = {
    "int": 3,
    "float": 2.5,
    "negative-float": -175.23,
    "numeric-text": "97.00",
    "exponent-text": "1e2",
    "plain-text": "Office Cleaning",
    "empty-text": "",
    "bool": True,
    "null": None,
    "nan": float("nan"),
    "infinity": float("inf"),
    "list": [1],
    "object": {"n": 1},
    # The float conversion boundary: finite as Decimal, out of float range.
    "overflow-text": "1e309",
    "huge-int": 10**400,
    # Below float range: stored as 0.0 or a subnormal, never non-finite.
    "underflow-text": "1e-400",
    "subnormal-text": "1e-309",
}
FIELD_KEYS = ("quantity", "unit_price", "description", "date")
TRANSPORT_CONTAINERS = ("array", "json-text")
OK_ADMITTED = {"description": "Office Cleaning", "quantity": 1.0, "unit_price": 97.0}


def _spec_oracle(key: str, value) -> tuple[bool, object]:
    """Spec-derived verdict for one field: (admitted, value as admitted)."""
    if key in ("quantity", "unit_price"):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return False, None
        try:
            number = float(Decimal(value) if isinstance(value, str) else value)
        except (InvalidOperation, OverflowError):
            return False, None
        return (True, number) if math.isfinite(number) else (False, None)
    if value is None or isinstance(value, str):
        return True, value
    return False, None


def _generated_line_items(key: str, family: str, container: str):
    line = {**_OK, key: VALUE_FAMILIES[family]}
    return [line] if container == "array" else json.dumps([line])


@pytest.mark.parametrize(
    "key, family, container",
    list(itertools.product(FIELD_KEYS, VALUE_FAMILIES, TRANSPORT_CONTAINERS)),
)
def test_generated_admission_matches_the_line_item_spec(key, family, container):
    admitted, expected_value = _spec_oracle(key, VALUE_FAMILIES[family])

    items, error = invoicing_server._admit_line_items(_generated_line_items(key, family, container))

    if admitted:
        assert (items, error) == ([{**OK_ADMITTED, key: expected_value}], None)
    else:
        assert items is None and error.startswith("Invalid line_items")


# --- through the real tools and repository (integration) ------------------------------

INVOICE_MIGRATIONS = ("045_invoices.sql", "047_invoice_extra_fields.sql")
SEEDED = [
    {"date": "11/02/2026", "description": "Office Cleaning", "quantity": 1, "unit_price": 97.0},
    {"date": "11/03/2026", "description": "Office Cleaning", "quantity": 1, "unit_price": 97.0},
]


def _with_amounts(lines: list[dict]) -> list[dict]:
    """The spec for a stored line: amount is quantity (default 1) x unit_price."""
    return [
        {
            **line,
            "amount": float(Decimal(str(line.get("quantity", 1))) * Decimal(str(line.get("unit_price", 0)))),
        }
        for line in lines
    ]


SEEDED_STORED = _with_amounts(SEEDED)


@pytest.fixture
async def ledger():
    """One real draft invoice in an isolated schema, served by the real repository."""
    asyncpg = pytest.importorskip("asyncpg")
    database_url = os.environ.get("ATLAS_RECEIVABLES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_RECEIVABLES_TEST_DATABASE_URL not set")

    import atlas_brain.storage.database as db_module
    from atlas_brain.storage.database import DatabasePool
    from atlas_brain.storage.repositories.invoice import get_invoice_repo

    schema = f"line_items_{uuid4().hex}"
    migrations = Path(__file__).parents[1] / "atlas_brain/storage/migrations"
    admin = await asyncpg.connect(database_url)
    pool = None
    previous_pool = db_module._db_pool
    try:
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        await admin.execute(f'SET search_path TO "{schema}"')
        await admin.execute("CREATE TABLE contacts (id UUID PRIMARY KEY)")
        for name in INVOICE_MIGRATIONS:
            await admin.execute((migrations / name).read_text())

        # The real application pool, pointed at the throwaway schema.
        wrapped = DatabasePool()
        pool = await asyncpg.create_pool(
            database_url, min_size=1, max_size=2, server_settings={"search_path": schema}
        )
        wrapped._pool = pool
        wrapped._initialized = True
        db_module._db_pool = wrapped

        repo = get_invoice_repo()
        invoice = await repo.create(
            customer_name="Brookstone Test",
            customer_email="ap@example.test",
            due_date=date(2026, 12, 31),
            issue_date=date(2026, 12, 1),
            line_items=[dict(line) for line in SEEDED],
            invoice_for="November cleaning",
            source="test",
            source_ref=f"test_invoicing_mcp_line_items_{uuid4()}",
        )
        yield {"repo": repo, "pool": pool, "invoice": invoice}
    finally:
        db_module._db_pool = previous_pool
        if pool is not None:
            await pool.close()
        try:
            await admin.execute("SET search_path TO public")
            await admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            await admin.close()


async def _stored_lines(ledger, invoice_id=None) -> list[dict]:
    invoice_id = invoice_id or ledger["invoice"]["id"]
    return (await ledger["repo"].get_by_id(UUID(str(invoice_id))))["line_items"]


async def _invoice_count(ledger) -> int:
    return await ledger["pool"].fetchval("SELECT count(*) FROM invoices")


def _db_args(ledger, tool: str, line_items) -> dict:
    if tool == "create_invoice":
        return {"customer_name": "Brookstone Test", "line_items": line_items}
    return {"invoice_id": ledger["invoice"]["invoice_number"], "line_items": line_items}


@pytest.mark.integration
@pytest.mark.parametrize(
    "path, line_items",
    [("mcp", LINES), ("mcp", json.dumps(LINES)), ("direct", LINES), ("direct", json.dumps(LINES))],
    ids=["mcp-array", "mcp-json-text", "direct-array", "direct-json-text"],
)
async def test_update_stores_admitted_lines(ledger, path, line_items):
    caller = _via_mcp if path == "mcp" else _direct

    result = await caller("update_invoice", _db_args(ledger, "update_invoice", line_items))

    assert result["success"] is True, result
    assert await _stored_lines(ledger) == _with_amounts(ADMITTED)
    stored = await ledger["repo"].get_by_id(ledger["invoice"]["id"])
    assert float(stored["total_amount"]) == 97.0 + 194.0 + 12.5


@pytest.mark.integration
async def test_create_stores_admitted_lines(ledger):
    result = await _via_mcp("create_invoice", _db_args(ledger, "create_invoice", LINES))

    assert result["success"] is True, result
    assert await _stored_lines(ledger, result["invoice"]["id"]) == _with_amounts(ADMITTED)


@pytest.mark.integration
@pytest.mark.parametrize(
    "line_items, total",
    [
        ([{"description": "Credit for duplicate payment", "quantity": 1, "unit_price": -175.23}], -175.23),
        ([{"description": f"Visit {n}", "quantity": 1, "unit_price": 10} for n in range(100)], 1000.0),
        ([], 0.0),
    ],
    ids=["negative-credit", "max-100", "empty"],
)
async def test_boundary_values_stored(ledger, line_items, total):
    result = await _via_mcp("update_invoice", _db_args(ledger, "update_invoice", line_items))

    assert result["success"] is True, result
    stored = await ledger["repo"].get_by_id(ledger["invoice"]["id"])
    assert len(stored["line_items"]) == len(line_items)
    assert float(stored["total_amount"]) == total


@pytest.mark.integration
@pytest.mark.parametrize("path", ["mcp", "direct"])
@pytest.mark.parametrize("line_items", ["omitted", None, ""], ids=["omitted", "null", "empty-string"])
async def test_update_without_line_items_leaves_lines_unchanged(ledger, path, line_items):
    arguments = {"invoice_id": ledger["invoice"]["invoice_number"], "notes": "Operator reviewed"}
    if line_items != "omitted":
        arguments["line_items"] = line_items
    caller = _via_mcp if path == "mcp" else _direct

    result = await caller("update_invoice", arguments)

    assert result["success"] is True, result
    stored = await ledger["repo"].get_by_id(ledger["invoice"]["id"])
    assert stored["line_items"] == SEEDED_STORED
    assert stored["notes"] == "Operator reviewed"


@pytest.mark.integration
@pytest.mark.parametrize(
    "tool, key, family, container",
    list(itertools.product(("update_invoice", "create_invoice"), FIELD_KEYS, VALUE_FAMILIES, TRANSPORT_CONTAINERS)),
)
async def test_generated_matrix_end_to_end(ledger, tool, key, family, container):
    admitted, expected_value = _spec_oracle(key, VALUE_FAMILIES[family])
    invoices_before = await _invoice_count(ledger)

    result = await _via_mcp(tool, _db_args(ledger, tool, _generated_line_items(key, family, container)))

    if not admitted:
        _assert_admission_rejected(result)
        assert await _stored_lines(ledger) == SEEDED_STORED
        assert await _invoice_count(ledger) == invoices_before
        return
    assert result["success"] is True, result
    invoice_id = ledger["invoice"]["id"] if tool == "update_invoice" else result["invoice"]["id"]
    assert await _stored_lines(ledger, invoice_id) == _with_amounts([{**OK_ADMITTED, key: expected_value}])


@pytest.mark.integration
@pytest.mark.parametrize("line_items", [LINES, json.dumps(LINES)], ids=["array", "json-text"])
async def test_draft_writer_update_stores_array_and_text(ledger, line_items):
    # Both forms were rejected on main: the Optional[str] parameter made FastMCP
    # turn the text into a list and then refuse the list.
    result = await _via_mcp(
        "update_draft_invoice",
        {"invoice_id": ledger["invoice"]["invoice_number"], "line_items": line_items},
        server=draft_writer,
    )

    assert result["success"] is True, result
    assert await _stored_lines(ledger) == _with_amounts(ADMITTED)


@pytest.mark.integration
async def test_draft_writer_create_stores_array_and_keeps_its_rules(ledger):
    created = await _via_mcp(
        "create_draft_invoice",
        {"customer_name": "Brookstone Test", "line_items": LINES, "idempotency_key": f"k-{uuid4()}"},
        server=draft_writer,
    )
    invoices_after_create = await _invoice_count(ledger)
    credit = await _via_mcp(
        "create_draft_invoice",
        {
            "customer_name": "Brookstone Test",
            "line_items": [{"description": "Credit", "quantity": 1, "unit_price": -5}],
            "idempotency_key": f"k-{uuid4()}",
        },
        server=draft_writer,
    )

    assert created["success"] is True, created
    # This server's own validator fills in the default quantity itself.
    expected = _with_amounts([*ADMITTED[:2], {**ADMITTED[2], "quantity": 1.0}])
    assert await _stored_lines(ledger, created["invoice"]["id"]) == expected
    # Its stricter rule still decides after the shared boundary.
    assert credit == {"success": False, "error": "Line item 1 unit_price must be non-negative"}
    assert await _invoice_count(ledger) == invoices_after_create


# The monthly generator's Per Hour placeholder: one line per date at quantity 0,
# with metadata.needs_hours set so approve_and_send refuses to mail it.
PLACEHOLDERS = [
    {
        "date": day,
        "description": "Daily Cleaning (hours TBD - update before sending)",
        "quantity": 0,
        "unit_price": 27.0,
    }
    for day in ("11/02/2026", "11/03/2026", "11/04/2026")
]


async def _placeholder_draft(ledger) -> dict:
    return await ledger["repo"].create(
        customer_name="Hourly Test",
        customer_email="ap@example.test",
        due_date=date(2026, 12, 31),
        issue_date=date(2026, 12, 1),
        line_items=[dict(line) for line in PLACEHOLDERS],
        invoice_for="Daily Cleaning - November 2026",
        source="test",
        source_ref=f"test_needs_hours_{uuid4()}",
        metadata={"needs_hours": True},
    )


@pytest.mark.integration
async def test_entered_hours_with_a_credit_clear_needs_hours_but_a_left_placeholder_does_not(ledger):
    """The FireFly shape: hours filled in plus a credit line must become
    sendable; the same update with one placeholder still at 0 must not."""
    filled = await _placeholder_draft(ledger)
    partial = await _placeholder_draft(ledger)
    hours_and_credit = [
        {"date": "11/02/2026", "description": "Daily Cleaning", "quantity": 3, "unit_price": 27},
        {"date": "11/03/2026", "description": "Daily Cleaning", "quantity": 3.08, "unit_price": 27},
        {"description": "Credit: May paid twice", "quantity": 1, "unit_price": -175.23},
    ]
    one_left = [*hours_and_credit[:2], dict(PLACEHOLDERS[2]), hours_and_credit[2]]

    for invoice, lines in ((filled, hours_and_credit), (partial, one_left)):
        updated = await _via_mcp("update_invoice", {"invoice_id": str(invoice["id"]), "line_items": lines})
        assert updated["success"] is True, updated

    async def needs_hours(invoice) -> object:
        stored = await ledger["repo"].get_by_id(UUID(str(invoice["id"])))
        return stored["metadata"].get("needs_hours")

    assert await needs_hours(filled) is False
    assert await needs_hours(partial) is True

    drafts = await _via_mcp("list_pending_drafts", {})
    blockers = {draft["invoice_number"]: draft["blockers"] for draft in drafts["drafts"]}
    assert blockers[filled["invoice_number"]] == []
    assert "needs_hours" in blockers[partial["invoice_number"]]

    dry_run = await _via_mcp(
        "approve_and_send",
        {"invoice_ids": [filled["invoice_number"], partial["invoice_number"]], "dry_run": True},
    )
    outcome = {detail["invoice"]: detail for detail in dry_run["details"]}
    assert outcome[filled["invoice_number"]]["status"] == "would_send"
    assert outcome[partial["invoice_number"]]["status"] == "skipped"
    assert "needs hours" in outcome[partial["invoice_number"]]["reason"]
