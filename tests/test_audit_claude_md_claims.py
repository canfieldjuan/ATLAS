from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_claude_md_claims.py"


def load_auditor():
    spec = importlib.util.spec_from_file_location("audit_claude_md_claims", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_header_pattern_matches_supported_shapes():
    auditor = load_auditor()

    standard = "### Email MCP Server (9 tools)\n"
    soft = "### B2B Churn Intelligence MCP Server (60+ tools)\n"
    multi = "### B2B Churn Intelligence MCP Server (83 tools, 17 modules)\n"

    assert auditor.HEADER_PATTERN.search(standard).group("count") == "9"
    assert auditor.HEADER_PATTERN.search(soft).group("count") == "60+"
    assert auditor.HEADER_PATTERN.search(multi).group("count") == "83"


def test_header_pattern_rejects_missing_close_paren():
    auditor = load_auditor()

    assert auditor.HEADER_PATTERN.search("### Email MCP Server (9 tools\n") is None


def test_header_pattern_requires_tools_token():
    auditor = load_auditor()

    assert auditor.HEADER_PATTERN.search("### Email MCP Server (9)\n") is None
    assert auditor.HEADER_PATTERN.search("### Email MCP Server (9 modules)\n") is None


def test_count_registered_tools_missing_file_returns_sentinel(tmp_path):
    auditor = load_auditor()

    result = auditor.count_registered_tools(tmp_path / "missing.py")

    assert result == auditor.MISSING_FILE
    assert result != -1


def test_count_registered_tools_counts_bare_and_called_tool_decorators(tmp_path):
    auditor = load_auditor()
    server = tmp_path / "server.py"
    server.write_text(
        "@mcp.tool\n"
        "def alpha():\n"
        "    pass\n\n"
        "@mcp.tool()\n"
        "def beta():\n"
        "    pass\n",
        encoding="utf-8",
    )

    assert auditor.count_registered_tools(server) == 2


def test_count_registered_tools_ignores_similar_non_tool_decorators(tmp_path):
    auditor = load_auditor()
    server = tmp_path / "server.py"
    server.write_text(
        "@mcp.toolbox\n"
        "def not_a_tool():\n"
        "    pass\n\n"
        "@mcp.tool_extra()\n"
        "def also_not_a_tool():\n"
        "    pass\n\n"
        "@mcp.tool(name='real')\n"
        "def real_tool():\n"
        "    pass\n",
        encoding="utf-8",
    )

    assert auditor.count_registered_tools(server) == 1



def test_count_registered_tools_counts_add_tool_registrations(tmp_path):
    """A server that publishes another module's function with mcp.add_tool
    publishes a tool, under name= when given, else the function's own name."""
    auditor = load_auditor()
    server = tmp_path / "server.py"
    server.write_text(
        "from . import invoicing_server as _full\n"
        "mcp.add_tool(_full.get_invoice)\n"
        "mcp.add_tool(local_function)\n"
        "mcp.add_tool(_full.list_invoices, name='list_all')\n"
        "mcp.add_tool(_full.get_invoice)\n"
        "other.add_tool(_full.not_a_tool)\n"
        "@mcp.tool()\n"
        "def beta():\n"
        "    pass\n",
        encoding="utf-8",
    )

    assert auditor.count_registered_tools(server) == 4
    names = auditor.registered_tool_names(server)
    assert set(names) == {"get_invoice", "local_function", "list_all", "beta"}


def test_registered_tool_names_refuses_an_unreadable_add_tool(tmp_path):
    import pytest

    auditor = load_auditor()
    server = tmp_path / "server.py"
    server.write_text("mcp.add_tool(make_tool())\n", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot read the tool name"):
        auditor.count_registered_tools(server)



def test_registered_tool_names_reads_or_refuses_every_name_form(tmp_path):
    """Generated over registration forms x name sources x argument placement,
    against an oracle from FastMCP's signatures (tool(name, ...),
    add_tool(fn, name, ...)): an absent or None name publishes the function's
    own name, a string literal publishes that string, and anything else is
    refused, never guessed."""
    import itertools

    import pytest

    auditor = load_auditor()
    name_sources = {
        "absent": (None, "fn"),
        "none": ("None", "fn"),
        "literal": ("'alias'", "alias"),
        "variable": ("PUBLIC_NAME", None),
        "call": ("make_name()", None),
        "fstring": ("f'{PREFIX}_x'", None),
        "integer": ("3", None),
    }
    forms = {
        "decorator": lambda args: f"@mcp.tool({args})\ndef fn():\n    pass\n",
        "add_tool": lambda args: f"mcp.add_tool(fn{', ' + args if args else ''})\n",
    }
    cases = []
    for (form, render), (source, (expression, expected)), placement in itertools.product(
        forms.items(), name_sources.items(), ("keyword", "positional")
    ):
        if expression is None:
            arguments = ""
        else:
            arguments = f"name={expression}" if placement == "keyword" else expression
        cases.append((f"{form}-{source}-{placement}", render(arguments), expected))
    cases += [
        ("bare-decorator", "@mcp.tool\ndef fn():\n    pass\n", "fn"),
        ("fn-keyword", "mcp.add_tool(fn=fn)\n", "fn"),
        ("fn-keyword-named", "mcp.add_tool(fn=fn, name='alias')\n", "alias"),
        ("decorator-kwargs", "@mcp.tool(**options)\ndef fn():\n    pass\n", None),
        ("decorator-args", "@mcp.tool(*names)\ndef fn():\n    pass\n", None),
        ("add_tool-kwargs", "mcp.add_tool(fn, **options)\n", None),
        ("add_tool-args", "mcp.add_tool(*registration)\n", None),
    ]
    for label, source, expected in cases:
        server = tmp_path / f"{label}.py"
        server.write_text(source, encoding="utf-8")
        if expected is None:
            with pytest.raises(ValueError, match="cannot read the tool name"):
                auditor.registered_tool_names(server)
        else:
            assert auditor.registered_tool_names(server) == [expected], label

def test_invoicing_readonly_server_count_includes_shared_registrations():
    auditor = load_auditor()

    readonly = auditor.MCP_DIR / "invoicing_readonly_server.py"

    assert auditor.count_registered_tools(readonly) == 9

def test_audit_claims_surfaces_unknown_server_header():
    auditor = load_auditor()

    rows = auditor.audit_claims("### New Thing MCP Server (1 tools)\n")

    assert ("New Thing", "1", "?", "UNKNOWN") in rows


def test_audit_claims_surfaces_malformed_mcp_heading():
    auditor = load_auditor()

    rows = auditor.audit_claims("### Email MCP Server (9 tools\n")

    assert ("Email", "(9 tools", "N/A", "MALFORMED") in rows


def test_audit_claims_surfaces_missing_count_as_malformed_heading():
    auditor = load_auditor()

    rows = auditor.audit_claims("### Email MCP Server (9)\n")

    assert ("Email", "(9)", "N/A", "MALFORMED") in rows


def test_audit_claims_surfaces_missing_expected_server():
    auditor = load_auditor()

    rows = auditor.audit_claims("### Email MCP Server (9 tools)\n")

    assert ("CRM", "MISSING", "N/A", "MISSING") in rows
    assert ("Content Ops Deflection Readonly", "MISSING", "N/A", "MISSING") in rows


def test_audit_claims_with_no_headers_reports_missing_expected_servers():
    auditor = load_auditor()

    rows = auditor.audit_claims("No MCP headings here.\n")

    assert ("CRM", "MISSING", "N/A", "MISSING") in rows
    assert ("Email", "MISSING", "N/A", "MISSING") in rows
