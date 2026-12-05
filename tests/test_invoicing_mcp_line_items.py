"""create_invoice / update_invoice: which line_items the invoicing MCP admits.

The tools used to declare line_items as JSON text. An MCP client that sent the
array itself was rejected before the tool ran, and JSON that was not a list of
objects reached the repository and came back as "Internal error". Line-item
edits therefore bypassed the MCP entirely.

Every case goes through the published boundary (`mcp.call_tool`,
`mcp.list_tools`) or through a direct Python call (how the draft-writer server
reaches update_invoice). The repository is a fake that records what it was
asked to write, so no database is touched.
"""

from __future__ import annotations

import itertools
import json
import math
from decimal import Decimal, InvalidOperation
from uuid import uuid4

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from atlas_brain.mcp import invoicing_draft_writer_server as draft_writer
from atlas_brain.mcp import invoicing_server

INVOICE_ID = uuid4()


class _FakeRepo:
    def __init__(self) -> None:
        self.update_calls: list[dict] = []
        self.create_calls: list[dict] = []

    async def get_by_number(self, number):
        return {"id": INVOICE_ID, "invoice_number": number, "status": "draft"}

    async def get_by_id(self, invoice_id):
        return {"id": invoice_id, "status": "draft"}

    async def update_invoice(self, **kwargs):
        self.update_calls.append(kwargs)
        return {"id": str(kwargs["invoice_id"]), "line_items": kwargs["line_items"]}

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return {"invoice_number": "INV-TEST-0001", "total_amount": 1.0}

    async def get_by_source_ref(self, source_ref):
        return None


class _FakeCrm:
    async def search_contacts(self, **_):
        return []

    async def log_interaction(self, **_):
        return None


@pytest.fixture
def repo(monkeypatch):
    fake = _FakeRepo()
    monkeypatch.setattr(invoicing_server, "_repo", lambda: fake)
    monkeypatch.setattr(draft_writer, "_repo", lambda: fake)
    monkeypatch.setattr(invoicing_server, "_crm", lambda: _FakeCrm())
    return fake


def _args(tool: str, line_items) -> dict:
    if tool == "create_invoice":
        return {"customer_name": "Brookstone Test", "line_items": line_items}
    return {"invoice_id": "INV-2026-Nov-0001", "line_items": line_items}


async def _via_mcp(tool: str, arguments: dict, server=invoicing_server) -> dict:
    """Call the published tool as an MCP client would; a boundary rejection
    is reported as success false so both rejection shapes compare alike."""
    try:
        result = await server.mcp.call_tool(tool, arguments)
    except ToolError as exc:
        return {"success": False, "error": str(exc)}
    content = result[0] if isinstance(result, tuple) else result
    (block,) = content
    return json.loads(block.text)


async def _direct(tool: str, arguments: dict) -> dict:
    return json.loads(await getattr(invoicing_server, tool)(**arguments))


async def _call(path: str, tool: str, line_items) -> dict:
    caller = _via_mcp if path == "mcp" else _direct
    return await caller(tool, _args(tool, line_items))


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


# --- admitted input ------------------------------------------------------------------

LINES = [
    {"date": "11/02/2026", "description": "Office Cleaning", "quantity": 1, "unit_price": 97, "kind": "visit"},
    {"date": "11/03/2026", "description": "Office Cleaning", "quantity": "2", "unit_price": "97.00"},
    {"description": "Supplies", "unit_price": 12.5},
]
STORED = [
    {"date": "11/02/2026", "description": "Office Cleaning", "quantity": 1.0, "unit_price": 97.0, "kind": "visit"},
    {"date": "11/03/2026", "description": "Office Cleaning", "quantity": 2.0, "unit_price": 97.0},
    # quantity omitted stays omitted: the repository applies its own default
    {"description": "Supplies", "unit_price": 12.5},
]


async def test_update_accepts_array(repo):
    result = await _via_mcp("update_invoice", _args("update_invoice", LINES))

    assert result["success"] is True
    (call,) = repo.update_calls
    assert call["invoice_id"] == INVOICE_ID
    assert call["line_items"] == STORED
    assert all(type(line) is dict for line in call["line_items"])


@pytest.mark.parametrize(
    "path, line_items",
    [("mcp", json.dumps(LINES)), ("direct", json.dumps(LINES)), ("direct", LINES)],
    ids=["mcp-string", "direct-string", "direct-list"],
)
async def test_update_accepts_json_string_and_direct_calls(repo, path, line_items):
    result = await _call(path, "update_invoice", line_items)

    assert result["success"] is True
    assert [c["line_items"] for c in repo.update_calls] == [STORED]


async def test_create_accepts_array(repo):
    result = await _via_mcp("create_invoice", _args("create_invoice", LINES))

    assert result["success"] is True
    (call,) = repo.create_calls
    assert call["line_items"] == STORED
    assert call["customer_name"] == "Brookstone Test"


@pytest.mark.parametrize(
    "line_items, stored",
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
@pytest.mark.parametrize("path", ["mcp", "direct"])
async def test_boundary_values_admitted(repo, path, line_items, stored):
    result = await _call(path, "update_invoice", line_items)

    assert result["success"] is True
    assert [c["line_items"] for c in repo.update_calls] == [stored]


@pytest.mark.parametrize("path", ["mcp", "direct"])
@pytest.mark.parametrize("line_items", ["omitted", None, ""], ids=["omitted", "null", "empty-string"])
async def test_update_without_line_items_leaves_lines_unchanged(repo, path, line_items):
    arguments = {"invoice_id": "INV-2026-Nov-0001", "notes": "Operator reviewed"}
    if line_items != "omitted":
        arguments["line_items"] = line_items
    caller = _via_mcp if path == "mcp" else _direct

    result = await caller("update_invoice", arguments)

    assert result["success"] is True
    (call,) = repo.update_calls
    assert call["line_items"] is None
    assert call["notes"] == "Operator reviewed"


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


@pytest.mark.parametrize("tool", ["update_invoice", "create_invoice"])
@pytest.mark.parametrize("path", ["mcp", "direct"])
@pytest.mark.parametrize("line_items", [c[1] for c in REJECTED_CASES], ids=[c[0] for c in REJECTED_CASES])
async def test_rejected_line_items_never_reach_the_repository(repo, tool, path, line_items):
    result = await _call(path, tool, line_items)

    assert result["success"] is False
    assert "line_items" in result["error"]
    assert result["error"] != "Internal error"
    assert repo.update_calls == []
    assert repo.create_calls == []


# --- generated admission matrix -----------------------------------------------------
#
# Grammar axes: field keys x value families x transport containers x tools. The
# verdict for every generated line comes from _spec_oracle, which restates the
# line-item spec (numbers are finite numbers or numeric text; description and
# date are text or null) without calling the code under test.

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
}
FIELD_KEYS = ("quantity", "unit_price", "description", "date")
TRANSPORT_CONTAINERS = ("mcp-array", "mcp-json-text", "direct-array", "direct-json-text")
_OK_STORED = {"description": "Office Cleaning", "quantity": 1.0, "unit_price": 97.0}


def _spec_oracle(key: str, value) -> tuple[bool, object]:
    """Spec-derived verdict for one field: (admitted, value as stored)."""
    if key in ("quantity", "unit_price"):
        if isinstance(value, bool) or value is None:
            return False, None
        if isinstance(value, (int, float)):
            return math.isfinite(value), float(value)
        if isinstance(value, str):
            try:
                number = Decimal(value)
            except InvalidOperation:
                return False, None
            return number.is_finite(), float(number)
        return False, None
    if value is None or isinstance(value, str):
        return True, value
    return False, None


@pytest.mark.parametrize(
    "tool, key, family, container",
    list(itertools.product(("update_invoice", "create_invoice"), FIELD_KEYS, VALUE_FAMILIES, TRANSPORT_CONTAINERS)),
)
async def test_generated_admission_matches_the_line_item_spec(repo, tool, key, family, container):
    value = VALUE_FAMILIES[family]
    admitted, stored = _spec_oracle(key, value)
    path, form = container.split("-", 1)
    line = {**_OK, key: value}
    line_items = [line] if form == "array" else json.dumps([line])

    result = await _call(path, tool, line_items)

    assert result["success"] is admitted, result
    calls = repo.update_calls if tool == "update_invoice" else repo.create_calls
    if admitted:
        assert [c["line_items"] for c in calls] == [[{**_OK_STORED, key: stored}]]
    else:
        assert repo.update_calls == [] and repo.create_calls == []


# --- the draft-writer server ----------------------------------------------------------


@pytest.mark.parametrize("line_items", [LINES, json.dumps(LINES)], ids=["array", "json-text"])
async def test_draft_writer_update_accepts_array_and_text(repo, line_items):
    # Both forms were rejected on main: the Optional[str] parameter made
    # FastMCP turn the text into a list and then refuse the list.
    result = await _via_mcp(
        "update_draft_invoice",
        {"invoice_id": "INV-2026-Nov-0001", "line_items": line_items},
        server=draft_writer,
    )

    assert result["success"] is True
    assert [c["line_items"] for c in repo.update_calls] == [STORED]


async def test_draft_writer_create_accepts_array_keeps_its_rules(repo):
    created = await _via_mcp(
        "create_draft_invoice",
        {"customer_name": "Brookstone Test", "line_items": LINES, "idempotency_key": "k-1"},
        server=draft_writer,
    )
    credit = await _via_mcp(
        "create_draft_invoice",
        {
            "customer_name": "Brookstone Test",
            "line_items": [{"description": "Credit", "quantity": 1, "unit_price": -5}],
            "idempotency_key": "k-2",
        },
        server=draft_writer,
    )

    assert created["success"] is True
    (call,) = repo.create_calls
    assert call["line_items"] == [
        {**STORED[0], "amount": 97.0},
        {**STORED[1], "amount": 194.0},
        {**STORED[2], "quantity": 1.0, "amount": 12.5},
    ]
    # This server's own stricter rule still decides after the shared boundary.
    assert credit == {"success": False, "error": "Line item 1 unit_price must be non-negative"}
