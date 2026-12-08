from __future__ import annotations

import pytest

from atlas_brain.mcp.auth import BearerAuthMiddleware
from atlas_brain.mcp import invoicing_readonly_server as readonly


READONLY_TOOLS = {
    "get_invoice",
    "list_invoices",
    "search_invoices",
    "list_pending_drafts",
    "customer_balance",
    "payment_history",
    "receivables_summary",
    "list_services",
    "get_service",
}

MUTATING_TOOLS = {
    "approve_and_send",
    "create_invoice",
    "create_service",
    "export_invoice_pdf",
    "mark_void",
    "record_payment",
    "send_invoice",
    "set_service_status",
    "update_invoice",
    "update_service",
}


def _tool_names() -> set[str]:
    return set(readonly.mcp._tool_manager._tools)


def test_invoicing_readonly_mcp_exposes_exact_read_tool_surface():
    assert _tool_names() == READONLY_TOOLS
    assert _tool_names().isdisjoint(MUTATING_TOOLS)


def test_invoicing_readonly_mcp_publishes_full_server_invoice_read_tools():
    """Contract D1: the shared invoice read tools are the write server's own
    functions, so the two servers publish one signature and one description."""
    for name in ("get_invoice", "list_invoices", "search_invoices", "list_pending_drafts"):
        assert readonly.mcp._tool_manager.get_tool(name).fn is getattr(readonly._full, name)


def test_invoicing_readonly_http_requires_bearer_token(monkeypatch):
    monkeypatch.delenv("ATLAS_MCP_AUTH_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="ATLAS_MCP_AUTH_TOKEN is required"):
        readonly._streamable_http_app()


def test_invoicing_readonly_http_wraps_with_bearer_auth(monkeypatch):
    monkeypatch.setenv("ATLAS_MCP_AUTH_TOKEN", "test-token-with-enough-entropy")

    app = readonly._streamable_http_app()

    assert isinstance(app, BearerAuthMiddleware)


@pytest.mark.parametrize("token", ["<token>", "token", "test-token", "test-readonly-token"])
def test_invoicing_readonly_http_rejects_placeholder_tokens(monkeypatch, token):
    monkeypatch.setenv("ATLAS_MCP_AUTH_TOKEN", token)

    with pytest.raises(RuntimeError, match="must not be a placeholder"):
        readonly._streamable_http_app()


def test_invoicing_readonly_http_rejects_short_tokens(monkeypatch):
    monkeypatch.setenv("ATLAS_MCP_AUTH_TOKEN", "short-token-value")

    with pytest.raises(RuntimeError, match="at least 24 characters"):
        readonly._streamable_http_app()
