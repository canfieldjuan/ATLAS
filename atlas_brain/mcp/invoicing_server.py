"""
Atlas Invoicing MCP Server.

Exposes invoice creation, payment tracking, and customer balance queries
to any MCP-compatible client (Claude Desktop, Cursor, custom agents).

Tools:
    create_invoice      -- create invoice with line items, contact lookup
    get_invoice         -- fetch by UUID or invoice number
    list_invoices       -- filter by status, contact_id, business_context_id
    update_invoice      -- edit draft invoices
    send_invoice        -- mark sent; optionally send via email
    approve_and_send    -- batch approve drafts: generate PDF, email, mark sent
    export_invoice_pdf  -- generate PDF for an invoice and save to disk
    record_customer_payment -- record one receipt across several invoices
    record_payment      -- record manual payment, auto-update status
    mark_void           -- void/cancel an invoice with reason
    customer_balance    -- outstanding balance by contact_id/phone/email
    payment_history     -- payment behavior analytics
    search_invoices     -- full-text search across invoices

Run:
    python -m atlas_brain.mcp.invoicing_server          # stdio
    python -m atlas_brain.mcp.invoicing_server --sse    # SSE HTTP
"""

import base64
import binascii
import functools
import hashlib
import json
import logging
import math
import os
import re
import sys
import uuid as _uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Annotated, Any, Callable, Literal, Optional, Union
from uuid import UUID

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.utilities.func_metadata import func_metadata
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)

from ..storage.availability import is_database_unavailable_error
from ..storage.repositories.invoice import INVOICE_STATUS_FILTERS, InvoiceQuery
from ._shared_database import shared_database_lifespan

logger = logging.getLogger("atlas.mcp.invoicing")

# Draft review codes used by list_pending_drafts. Blockers mirror the gates in
# approve_and_send -- an invoice with any blocker will NOT be mailed. Warnings
# are sendable but worth a human glance before approve.
_BLOCKER_NEEDS_HOURS = "needs_hours"
_BLOCKER_NO_EMAIL = "no_email"
_WARNING_SUBTOTAL_ZERO = "subtotal_zero"
_WARNING_NO_CONTACT = "no_contact_id"
_MIN_HTTP_AUTH_TOKEN_LENGTH = 24
_PLACEHOLDER_HTTP_AUTH_TOKENS = {
    "<token>",
    "change-me",
    "changeme",
    "password",
    "secret",
    "test-token",
    "token",
}


PositiveCents = Annotated[int, Field(strict=True, gt=0)]


class CustomerPaymentAllocation(BaseModel):
    """Integer-cent allocation accepted by the multi-invoice payment tool."""

    invoice_id: str = Field(min_length=1)
    amount_cents: PositiveCents


MAX_INVOICE_LINE_ITEMS = 100

def _to_finite_float(value: Decimal) -> float:
    """Convert an admitted number to the float it is stored as.

    The check runs on the converted value: text such as "1e309" is a finite
    Decimal but overflows to infinity as a float, and would then reach the
    repository as an infinite quantity. Amounts the invoice columns can hold
    (NUMERIC(12,2)) convert exactly to the cent, so nothing storable is lost.
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("number is too large to store")
    return number


# A finite number, or numeric text such as the "97.00" that approved commercial
# billing lines store, that fits a finite float. Booleans, null, NaN, Infinity
# and out-of-range values are rejected. Stored as float, which is what MCP
# callers have always stored.
LineItemNumber = Annotated[
    Decimal,
    Field(allow_inf_nan=False),
    AfterValidator(_to_finite_float),
]


class InvoiceLineItemInput(BaseModel):
    """One invoice line, as the tools that create or edit an invoice accept it.

    Only the fields the repository, PDF and email read for totals and dates
    are typed. Any other key (kind, flat_fee, discount, rate, ...) is kept
    as given: stored line items are an open dict, and an edit that dropped
    those keys would lose data.
    """

    model_config = ConfigDict(extra="allow")

    description: Optional[str] = None
    quantity: LineItemNumber = Decimal(1)
    unit_price: LineItemNumber = Decimal(0)
    date: Optional[str] = None


InvoiceLineItems = Annotated[
    list[InvoiceLineItemInput], Field(max_length=MAX_INVOICE_LINE_ITEMS)
]
_LINE_ITEMS_ADAPTER = TypeAdapter(InvoiceLineItems)


def _admit_line_items(value: Any) -> tuple[Optional[list[dict]], Optional[str]]:
    """The single admission decision for line_items on every entry path.

    FastMCP already validates an array against InvoiceLineItems, but a JSON
    string and a direct Python call (the draft-writer server delegates here
    with its string) arrive unvalidated, so everything is validated again.
    Returns (items, None) or (None, error); items are plain dicts holding only
    the keys the caller sent, so the repository's own defaults still apply.
    """
    try:
        if isinstance(value, str):
            items = _LINE_ITEMS_ADAPTER.validate_json(value)
        else:
            items = _LINE_ITEMS_ADAPTER.validate_python(value)
    except ValidationError as exc:
        problems = []
        for error in exc.errors(include_url=False)[:3]:
            where = "".join(
                f"[{part}]" if isinstance(part, int) else f".{part}"
                for part in error["loc"]
            )
            problems.append(f"line_items{where}: {error['msg']}")
        return None, "Invalid line_items: " + "; ".join(problems)
    return [item.model_dump(exclude_unset=True) for item in items], None


async def _prepare_invoicing_database(
    pool,
    *,
    run_migrations_fn,
    receivables_ready_fn,
) -> None:
    """Prepare the standalone finance writer before exposing any tools.

    Runs once per process through the shared MCP database owner
    (``_shared_database``), never once per session, and never closes the pool.
    """
    if not pool.is_initialized:
        raise RuntimeError("Invoicing MCP requires an initialized database pool")
    await run_migrations_fn(pool)
    if not await receivables_ready_fn(pool):
        raise RuntimeError(
            "Invoicing MCP requires a complete receivables schema"
        )
    logger.info(
        "Invoicing MCP: DB pool initialized, migrated, and schema-ready"
    )


async def _prepare(pool) -> None:
    """Run the full migration chain and the receivables readiness check."""
    from ..services.receivables import ReceivablesService
    from ..storage.migrations import run_migrations

    await _prepare_invoicing_database(
        pool,
        run_migrations_fn=run_migrations,
        receivables_ready_fn=lambda candidate: ReceivablesService(candidate).is_ready(),
    )


_lifespan = shared_database_lifespan(_prepare)


# Contract D3 (plans/PR-Invoicing-MCP-Small-Model-Contract.md): the routing
# rule that opens receivables_summary's description, with the tool named, for
# the instructions of both servers that publish that tool.
RECEIVABLES_ROUTING_RULE = (
    "For any question about what is owed, call receivables_summary first. "
    "Do not add up invoice lists yourself."
)


mcp = FastMCP(
    "atlas-invoicing",
    instructions=(
        "Invoicing server for Atlas. "
        "Create invoices, record payments, track customer balances. "
        "Manual payment tracking only (no auto-charge). "
        "Invoice numbers follow INV-YYYY-NNNN format. "
        + RECEIVABLES_ROUTING_RULE
    ),
    lifespan=_lifespan,
)


def _repo():
    from ..storage.repositories.invoice import get_invoice_repo
    return get_invoice_repo()


def _crm():
    from ..services.crm_provider import get_crm_provider
    return get_crm_provider()


def _is_uuid(value: str) -> bool:
    try:
        _uuid.UUID(value)
        return True
    except (ValueError, AttributeError):
        return False


def _authenticated_streamable_http_app(token: str, app_factory: Any):
    """Validate HTTP auth before constructing the write-capable MCP app."""
    from .auth import BearerAuthMiddleware

    token = token.strip()
    if not token:
        raise RuntimeError("ATLAS_MCP_AUTH_TOKEN is required for invoicing HTTP")
    if token.lower() in _PLACEHOLDER_HTTP_AUTH_TOKENS:
        raise RuntimeError("ATLAS_MCP_AUTH_TOKEN must not be a placeholder")
    if len(token) < _MIN_HTTP_AUTH_TOKEN_LENGTH:
        raise RuntimeError(
            f"ATLAS_MCP_AUTH_TOKEN must be at least {_MIN_HTTP_AUTH_TOKEN_LENGTH} characters"
        )
    return BearerAuthMiddleware(app_factory(), token=token)


def _streamable_http_app():
    """Build the full write-capable HTTP surface with mandatory bearer auth."""
    from ..config import settings

    return _authenticated_streamable_http_app(
        settings.mcp.auth_token,
        mcp.streamable_http_app,
    )


# Contract E1 (plans/PR-MCP-Shared-Database-Lifecycle.md): an unavailable
# database is its own retryable outcome, never "not found" or a bare
# "Internal error".
_DATABASE_UNAVAILABLE_RESPONSE = {
    "success": False,
    "error_code": "database_unavailable",
    "retryable": True,
    "error": "The invoicing database is unavailable; retry shortly.",
}


# Contract E4 (plans/PR-MCP-Retry-Safety-Contract.md): a write that a repeat
# would duplicate must not invite a retry once its write has begun.
_OUTCOME_UNKNOWN_RESPONSE = {
    "success": False,
    "error_code": "database_unavailable",
    "retryable": False,
    "outcome": "unknown",
    "error": (
        "The invoicing database became unavailable during this change, so it "
        "may or may not have been saved. Check before retrying."
    ),
}

# Contract E4, criterion 19: every published tool of the invoicing write,
# read-only and draft-writer servers declares whether repeating it after an
# outage can repeat its effect. tests/test_invoicing_mcp_outage_reporting.py
# compares this table with the servers' registered tools, so a new tool cannot
# silently default to "retryable".
TOOL_RETRY_CLASSES: dict[str, str] = {
    # Reads: repeating cannot change anything.
    "get_invoice": "read",
    "list_invoices": "read",
    "search_invoices": "read",
    "customer_balance": "read",
    "payment_history": "read",
    "receivables_summary": "read",
    "list_services": "read",
    "get_service": "read",
    "list_pending_drafts": "read",
    # State-setting writes: a repeat ends in the same state.
    "update_invoice": "state_setting",
    "send_invoice": "state_setting",
    "mark_void": "state_setting",
    "update_service": "state_setting",
    "set_service_status": "state_setting",
    "export_invoice_pdf": "state_setting",
    "update_draft_invoice": "state_setting",
    # Writes deduplicated by a required key.
    "restore_voided_invoice": "keyed",
    "record_customer_payment": "keyed",
    "create_draft_invoice": "keyed",
    # Writes a repeat would duplicate (record_payment is keyed for a call that
    # supplies idempotency_key; without one, each call is a new payment).
    "create_invoice": "repeat_duplicating",
    "create_service": "repeat_duplicating",
    "record_payment": "repeat_duplicating",
    "approve_and_send": "repeat_duplicating",
}


def _database_unavailable_json() -> str:
    return json.dumps(_DATABASE_UNAVAILABLE_RESPONSE)


def _tool_failure_json(
    exc: BaseException,
    operation: str,
    *,
    repeat_would_duplicate: bool = False,
    **failure_fields: Any,
) -> str:
    """Answer a tool's unexpected failure (contract E1, E3 and E4).

    An unavailable database (``is_database_unavailable_error``) returns the
    retryable E1 payload, unless ``repeat_would_duplicate`` says a write that
    a repeat would duplicate had begun: then it returns the non-retryable
    outcome-unknown payload. Anything else keeps the tool's existing failure
    payload and its "Internal error" text, plus ``error_code: internal_error``
    and ``retryable: false``. Call it from inside the ``except`` block, so the
    logged traceback is the failure's.
    """
    if is_database_unavailable_error(exc):
        logger.warning("%s: invoicing database unavailable (%s)", operation, type(exc).__name__)
        if repeat_would_duplicate:
            return json.dumps(_OUTCOME_UNKNOWN_RESPONSE)
        return _database_unavailable_json()
    logger.exception("%s error", operation)
    return json.dumps(
        {**failure_fields, "error": "Internal error", "error_code": "internal_error", "retryable": False}
    )


_MAX_CUSTOMER_CANDIDATES = 10


@dataclass(frozen=True)
class _ContactResolution:
    """Contract E2, C1 and C2: every way a customer lookup can end.

    ``resolved`` names exactly one existing contact. ``ambiguous`` carries the
    candidates a phone or email matched. ``not_found`` means the lookup
    completed and matched nothing; ``unknown_contact_id`` says the caller
    named a contact_id that names no contact. ``no_identifier`` means there
    was nothing to look up. ``unavailable`` means the lookup could not run.
    """

    status: Literal["resolved", "ambiguous", "not_found", "no_identifier", "unavailable"]
    contact_id: Optional[str] = None
    unknown_contact_id: bool = False
    candidates: tuple[dict[str, Any], ...] = ()
    candidates_truncated: bool = False


def _customer_candidate(contact: dict[str, Any]) -> dict[str, Any]:
    return {
        "contact_id": str(contact.get("id")),
        "name": contact.get("full_name"),
        "email": contact.get("email"),
        "phone": contact.get("phone"),
    }


async def _resolve_contact_id(
    contact_id: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
) -> _ContactResolution:
    """The one customer lookup of the invoicing tools; it never guesses.

    A ``contact_id`` must name an existing contact (C2); it is never replaced
    by a phone or email match. A phone, then an email, resolves only when it
    matches exactly one contact; more than one is ``ambiguous`` (C1). An
    unavailable database is ``unavailable``. Any other failure propagates to
    the tool, which reports it as an internal error, never as "not found".
    """
    crm = _crm()
    try:
        if contact_id:
            if _is_uuid(contact_id):
                canonical = str(_uuid.UUID(contact_id))
                if await crm.get_contact(canonical) is not None:
                    return _ContactResolution("resolved", canonical)
            return _ContactResolution("not_found", unknown_contact_id=True)
        if not phone and not email:
            return _ContactResolution("no_identifier")
        for criteria in ({"phone": phone}, {"email": email}):
            if not next(iter(criteria.values())):
                continue
            # One more than is listed, so a longer match list is reported as cut.
            results = await crm.search_contacts(**criteria, limit=_MAX_CUSTOMER_CANDIDATES + 1)
            if len(results) == 1:
                return _ContactResolution("resolved", str(results[0].get("id")))
            if results:
                return _ContactResolution(
                    "ambiguous",
                    candidates=tuple(
                        _customer_candidate(contact)
                        for contact in results[:_MAX_CUSTOMER_CANDIDATES]
                    ),
                    candidates_truncated=len(results) > _MAX_CUSTOMER_CANDIDATES,
                )
    except Exception as exc:
        if not is_database_unavailable_error(exc):
            raise
        logger.warning("Contact resolution failed: invoicing database unavailable (%s)", type(exc).__name__)
        return _ContactResolution("unavailable")
    return _ContactResolution("not_found")


def _ambiguous_customer_json(resolution: _ContactResolution, **fields: Any) -> str:
    """Contract C1: more than one customer matched; the caller must choose."""
    return json.dumps(
        {
            **fields,
            "found": False,
            "error_code": "ambiguous_customer",
            "retryable": False,
            "candidates": list(resolution.candidates),
            "candidates_truncated": resolution.candidates_truncated,
            "error": "More than one customer matches; call again with contact_id.",
        },
        default=str,
    )


def _customer_lookup_refusal(resolution: _ContactResolution) -> Optional[str]:
    """What a read tool answers when the lookup did not name one customer."""
    if resolution.status == "unavailable":
        return _database_unavailable_json()
    if resolution.status == "ambiguous":
        return _ambiguous_customer_json(resolution)
    if resolution.status == "no_identifier":
        return _refusal_json("invalid_argument", "Provide contact_id, phone, or email.")
    if resolution.status == "not_found":
        return json.dumps(
            {"found": False, "error": "Customer not found", "error_code": "customer_not_found"}
        )
    return None


async def _log_crm(contact_id: Optional[str], interaction_type: str, summary: str):
    """Log a CRM interaction if contact_id is set."""
    if not contact_id:
        return
    try:
        await _crm().log_interaction(
            contact_id=contact_id,
            interaction_type=interaction_type,
            summary=summary,
        )
    except Exception as e:
        logger.warning("CRM interaction log failed: %s", e)


# ---------------------------------------------------------------------------
# Tool: create_invoice
# ---------------------------------------------------------------------------

@mcp.tool()
async def create_invoice(
    customer_name: str,
    line_items: Union[InvoiceLineItems, str],
    due_days: int = 30,
    contact_id: Optional[str] = None,
    customer_email: Optional[str] = None,
    customer_phone: Optional[str] = None,
    customer_address: Optional[str] = None,
    tax_rate: float = 0.0,
    discount_amount: float = 0.0,
    invoice_for: Optional[str] = None,
    contact_name: Optional[str] = None,
    notes: Optional[str] = None,
    source: str = "mcp_tool",
    business_context_id: Optional[str] = None,
) -> str:
    """
    Create a new invoice.

    line_items: array of {description, quantity, unit_price, date?} objects
                (or the same array as a JSON string); at most 100 lines.
                Other keys on a line are kept as given.
    due_days: days from today until due (default 30)
    contact_id: UUID of CRM contact (auto-resolved from phone/email if omitted)
    tax_rate: decimal tax rate (e.g. 0.0825 for 8.25%)
    invoice_for: description of what the invoice covers (e.g. "Office Cleaning - January 2026")
    contact_name: name of the contact person at the customer
    """
    if not customer_name or not customer_name.strip():
        return json.dumps({"success": False, "error": "customer_name is required"})

    items, items_error = _admit_line_items(line_items)
    if items_error:
        return json.dumps({"success": False, "error": items_error})

    # Resolve contact. A phone or email that matches nobody keeps today's
    # behavior (no contact on the invoice). An outage, an ambiguous match (C1)
    # or an unknown contact_id (C2) must not create an invoice.
    try:
        resolution = await _resolve_contact_id(contact_id, customer_phone, customer_email)
    except Exception as exc:
        return _tool_failure_json(exc, "create_invoice", success=False)
    if resolution.status == "unavailable":
        return _database_unavailable_json()
    if resolution.status == "ambiguous":
        return _ambiguous_customer_json(resolution, success=False)
    if resolution.unknown_contact_id:
        # C2: a contact_id that names no contact is refused, not dropped.
        return json.dumps(
            {
                "success": False,
                "found": False,
                "error": "Customer not found: no customer has that contact_id.",
                "error_code": "customer_not_found",
                "retryable": False,
            }
        )
    resolved_contact = resolution.contact_id if resolution.status == "resolved" else None
    cid = _uuid.UUID(resolved_contact) if resolved_contact else None

    due_days = max(0, min(due_days, 365))
    tax_rate = max(0.0, min(tax_rate, 1.0))
    discount_amount = max(0.0, discount_amount)
    due = date.today() + timedelta(days=due_days)

    try:
        invoice = await _repo().create(
            customer_name=customer_name,
            due_date=due,
            line_items=items,
            contact_id=cid,
            customer_email=customer_email,
            customer_phone=customer_phone,
            customer_address=customer_address,
            tax_rate=tax_rate,
            discount_amount=discount_amount,
            invoice_for=invoice_for,
            contact_name=contact_name,
            source=source,
            business_context_id=business_context_id,
            notes=notes,
        )

        # CRM log
        await _log_crm(
            resolved_contact, "invoice",
            f"Invoice {invoice['invoice_number']} created for ${invoice['total_amount']:.2f}",
        )

        return json.dumps({"success": True, "invoice": invoice}, default=str)
    except Exception as exc:
        # The guarded block begins with the insert, so an outage here may
        # have saved the invoice; with no key, a repeat would duplicate it (E4).
        return _tool_failure_json(exc, "create_invoice", repeat_would_duplicate=True, success=False)


# ---------------------------------------------------------------------------
# Shared read model (plans/PR-Invoicing-MCP-Small-Model-Contract.md)
# ---------------------------------------------------------------------------

# Contract V1 / L5: the status filter is a closed vocabulary, published in the
# tool schema, owned by the invoice repository.
InvoiceStatusFilter = Literal[INVOICE_STATUS_FILTERS]

_ISO_DATE_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}")


def _refuse_boolean(value: Any) -> Any:
    """JSON true/false are not numbers; pydantic's lax int would read them as 1/0."""
    if isinstance(value, bool):
        raise ValueError("must be a number, not true or false")
    return value


def _iso_date(value: Any) -> Any:
    """Contract L5: a date filter is an ISO date, YYYY-MM-DD.

    A date object (a direct Python call) passes. A date and time, a timestamp,
    a week date or a compact date is refused rather than reinterpreted.
    """
    if isinstance(value, datetime):
        raise ValueError("must be a date (YYYY-MM-DD), not a date and time")
    if isinstance(value, date):
        return value
    if isinstance(value, str) and _ISO_DATE_TEXT.fullmatch(value):
        return date.fromisoformat(value)
    raise ValueError("must be an ISO date (YYYY-MM-DD)")


InvoiceListLimit = Annotated[int, Field(ge=1, le=100), BeforeValidator(_refuse_boolean)]
DraftListLimit = Annotated[int, Field(ge=1, le=200), BeforeValidator(_refuse_boolean)]
SummaryLimit = Annotated[int, Field(ge=1, le=200), BeforeValidator(_refuse_boolean)]
IsoDate = Annotated[date, BeforeValidator(_iso_date)]

# Contract L1: the keys of one list row, in order.
INVOICE_LIST_ROW_KEYS = (
    "invoice_number",
    "customer_name",
    "status",
    "payment_state",
    "amount_owed",
    "days_past_due",
    "due_date",
    "issue_date",
    "total_amount",
    "amount_paid",
    "invoice_id",
    "contact_id",
    "reminder_count",
    "line_item_count",
    "is_test",
)

_CURSOR_VERSION = 1
_INVOICE_CURSOR_KIND = "invoices"
_SUMMARY_CURSOR_KIND = "receivables_summary"


def _refusal_json(error_code: str, message: str) -> str:
    """A request this server will not answer as asked; repeating it cannot help."""
    return json.dumps(
        {"success": False, "error_code": error_code, "retryable": False, "error": message}
    )


@functools.cache
def _argument_model(tool: Callable[..., Any]) -> type[BaseModel]:
    # The same argument model FastMCP validates an MCP call against.
    return func_metadata(tool).arg_model


def _admit_arguments(
    tool: Callable[..., Any], arguments: dict[str, Any]
) -> tuple[Optional[BaseModel], Optional[str]]:
    """Contract L5: the one admission decision for a read tool's arguments.

    An MCP call is validated by FastMCP before the tool runs; a direct Python
    call is not, so each read tool revalidates here against the same model and
    answers ``invalid_argument`` instead of reading a malformed filter as none.
    """
    try:
        return _argument_model(tool).model_validate(arguments), None
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        return None, _refusal_json("invalid_argument", problems)


class _InvalidCursor(ValueError):
    pass


def _query_fingerprint(kind: str, filters: dict[str, Any]) -> str:
    canonical = json.dumps({"kind": kind, **filters}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _encode_cursor(kind: str, fingerprint: str, key: list[str]) -> str:
    payload = {"v": _CURSOR_VERSION, "k": kind, "f": fingerprint, "key": key}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str, kind: str, fingerprint: str) -> list[Any]:
    """Return the keyset position a cursor carries, or raise _InvalidCursor.

    A cursor is bound to the query that issued it: following one with other
    filters would silently return part of a different list.
    """
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        raw = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, binascii.Error) as exc:
        raise _InvalidCursor("cursor is not one this server issued") from exc
    if (
        not isinstance(payload, dict)
        or type(payload.get("v")) is not int
        or payload.get("v") != _CURSOR_VERSION
        or payload.get("k") != kind
        or not isinstance(payload.get("key"), list)
    ):
        raise _InvalidCursor("cursor is not one this server issued")
    if payload.get("f") != fingerprint:
        raise _InvalidCursor(
            "cursor belongs to a different query; repeat the same filters, "
            "or start again without cursor"
        )
    return payload["key"]


def _cursor_position(cursor: str, fingerprint: str) -> tuple[datetime, UUID]:
    """The one admission of an invoice-list cursor: its (created_at, id) position.

    Only a cursor this server issued for this query is admitted: base64url
    JSON, version 1, kind "invoices", this query's fingerprint, and a key of a
    timezone-aware ISO timestamp and a UUID.
    """
    key = _decode_cursor(cursor, _INVOICE_CURSOR_KIND, fingerprint)
    try:
        created_text, id_text = key
        created_at, invoice_id = datetime.fromisoformat(created_text), UUID(id_text)
    except (ValueError, TypeError, AttributeError) as exc:
        raise _InvalidCursor("cursor is not one this server issued") from exc
    if created_at.tzinfo is None:
        raise _InvalidCursor("cursor is not one this server issued")
    return created_at, invoice_id


def _summary_cursor_position(cursor: str, fingerprint: str) -> tuple[Decimal, str, str]:
    """The one admission of a receivables-summary cursor: its sort position.

    The key is the last row's amount owed (a finite decimal above zero), its
    contact key (a canonical UUID, or empty for a customer with no contact)
    and its name key (empty unless the contact key is).
    """
    key = _decode_cursor(cursor, _SUMMARY_CURSOR_KIND, fingerprint)
    try:
        owed_text, contact_key, name_key = key
        if not all(isinstance(part, str) for part in key):
            raise TypeError("cursor key parts must be text")
        owed = Decimal(owed_text)
        if not owed.is_finite() or owed <= 0 or str(owed) != owed_text:
            raise ValueError("cursor amount is not one this server issued")
        if contact_key:
            if str(UUID(contact_key)) != contact_key or name_key:
                raise ValueError("cursor contact is not one this server issued")
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise _InvalidCursor("cursor is not one this server issued") from exc
    return owed, contact_key, name_key


async def _unknown_contact_json(contact_id: Optional[UUID]) -> Optional[str]:
    """Contract L5: a contact_id that names no contact is not an empty list."""
    if contact_id is None:
        return None
    if await _crm().get_contact(str(contact_id)) is None:
        return _refusal_json("customer_not_found", "No customer has that contact_id.")
    return None


async def _invoice_list_json(
    *,
    status: Optional[str],
    contact_id: Optional[UUID],
    business_context_id: Optional[str],
    keyword: Optional[str],
    from_date: Optional[date],
    to_date: Optional[date],
    include_test: bool,
    cursor: Optional[str],
    limit: int,
) -> str:
    """Contract L1 to L4: one compact, honestly paged page of invoices."""
    query = InvoiceQuery(
        status=status,
        contact_id=contact_id,
        business_context_id=business_context_id,
        keyword=keyword,
        from_date=from_date,
        to_date=to_date,
        include_test=include_test,
    )
    fingerprint = _query_fingerprint(
        _INVOICE_CURSOR_KIND,
        {
            "status": status,
            "contact_id": contact_id,
            "business_context_id": business_context_id or None,
            "keyword": keyword or None,
            "from_date": from_date,
            "to_date": to_date,
            "include_test": include_test,
        },
    )
    after = None
    if cursor is not None:
        try:
            after = _cursor_position(cursor, fingerprint)
        except _InvalidCursor as exc:
            return _refusal_json("invalid_argument", f"cursor: {exc}")
    not_found = await _unknown_contact_json(contact_id)
    if not_found is not None:
        return not_found

    page = await _repo().list_invoice_page(query, limit=limit, after=after)
    rows = [{key: row[key] for key in INVOICE_LIST_ROW_KEYS} for row in page.rows]
    next_cursor = None
    if page.next_after is not None:
        last_created_at, last_id = page.next_after
        next_cursor = _encode_cursor(
            _INVOICE_CURSOR_KIND, fingerprint, [last_created_at.isoformat(), str(last_id)]
        )
    return json.dumps(
        {
            "as_of": page.as_of.isoformat(),
            "invoices": rows,
            "returned": len(rows),
            "total_matching": page.total_matching,
            "has_more": page.has_more,
            "next_cursor": next_cursor,
        }
    )


# ---------------------------------------------------------------------------
# Tool: get_invoice
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_invoice(invoice_id: str) -> str:
    """
    Fetch one invoice's full record by UUID or invoice number (e.g. INV-2026-0001).

    Use this for line items and payments; the list tools return compact rows.
    The record includes payment_state, amount_owed, days_past_due (counted to
    the returned as_of date) and is_test.
    """
    try:
        repo = _repo()
        if _is_uuid(invoice_id):
            record = await repo.get_invoice_record(invoice_id=_uuid.UUID(invoice_id))
        else:
            record = await repo.get_invoice_record(invoice_number=invoice_id)

        inv = record.invoice
        if inv is None:
            return json.dumps({"found": False, "invoice": None})

        payments = await repo.get_payments(inv["id"])
        inv["payments"] = payments
        return json.dumps(
            {"found": True, "as_of": record.as_of.isoformat(), "invoice": inv}, default=str
        )
    except Exception as exc:
        return _tool_failure_json(exc, "get_invoice", found=False, invoice=None)


# ---------------------------------------------------------------------------
# Tool: list_invoices
# ---------------------------------------------------------------------------

@mcp.tool()
async def list_invoices(
    status: Optional[InvoiceStatusFilter] = None,
    contact_id: Optional[UUID] = None,
    business_context_id: Optional[str] = None,
    include_test: bool = False,
    cursor: Optional[str] = None,
    limit: InvoiceListLimit = 25,
) -> str:
    """
    List invoices, newest first. Same query as search_invoices without the
    keyword and date-range filters.

    status: draft | sent | partial | overdue | paid | void, or open (sent,
    partial or overdue). contact_id: the customer's CRM UUID.

    Rows are compact; call get_invoice for line items and payments. To add up
    what is owed, sum amount_owed (0 unless payment_state is unpaid or
    partial), never total_amount. total_matching counts every matching
    invoice; while has_more is true, call again with next_cursor and the same
    filters for the next page. Test fixtures are hidden unless include_test is
    true.
    """
    arguments, error = _admit_arguments(list_invoices, {
        "status": status,
        "contact_id": contact_id,
        "business_context_id": business_context_id,
        "include_test": include_test,
        "cursor": cursor,
        "limit": limit,
    })
    if error is not None:
        return error
    try:
        return await _invoice_list_json(
            status=arguments.status,
            contact_id=arguments.contact_id,
            business_context_id=arguments.business_context_id,
            keyword=None,
            from_date=None,
            to_date=None,
            include_test=arguments.include_test,
            cursor=arguments.cursor,
            limit=arguments.limit,
        )
    except Exception as exc:
        return _tool_failure_json(exc, "list_invoices", invoices=[])


# ---------------------------------------------------------------------------
# Tool: update_invoice
# ---------------------------------------------------------------------------

@mcp.tool()
async def update_invoice(
    invoice_id: str,
    line_items: Optional[Union[InvoiceLineItems, str]] = None,
    due_date: Optional[str] = None,
    notes: Optional[str] = None,
    tax_rate: Optional[float] = None,
    discount_amount: Optional[float] = None,
    invoice_for: Optional[str] = None,
    contact_name: Optional[str] = None,
) -> str:
    """
    Edit a draft invoice. Only draft invoices can be modified.

    line_items: array of {description, quantity, unit_price, date?} objects
                (or the same array as a JSON string) that REPLACES every
                line; at most 100. Other keys on a line are kept as given.
                Omit it (or pass null or "") to leave the lines unchanged.
    due_date: ISO date string (YYYY-MM-DD)
    invoice_for: description of what the invoice covers
    contact_name: name of the contact person at the customer
    """
    items: Optional[list[dict]] = None
    if line_items is not None and line_items != "":
        items, items_error = _admit_line_items(line_items)
        if items_error:
            return json.dumps({"success": False, "error": items_error})

    dd = date.fromisoformat(due_date) if due_date else None
    if tax_rate is not None:
        tax_rate = max(0.0, min(tax_rate, 1.0))
    if discount_amount is not None:
        discount_amount = max(0.0, discount_amount)

    try:
        repo = _repo()
        if _is_uuid(invoice_id):
            iid = _uuid.UUID(invoice_id)
        else:
            inv = await repo.get_by_number(invoice_id)
            if not inv:
                return json.dumps({"success": False, "error": "Invoice not found"})
            iid = inv["id"]

        updated = await repo.update_invoice(
            invoice_id=iid,
            line_items=items,
            due_date=dd,
            notes=notes,
            tax_rate=tax_rate,
            discount_amount=discount_amount,
            invoice_for=invoice_for,
            contact_name=contact_name,
        )
        if updated is None:
            return json.dumps({"success": False, "error": "Invoice not found or not in draft status"})
        return json.dumps({"success": True, "invoice": updated}, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "update_invoice", success=False)


# ---------------------------------------------------------------------------
# Tool: send_invoice
# ---------------------------------------------------------------------------

@mcp.tool()
async def send_invoice(
    invoice_id: str,
    method: str = "manual",
) -> str:
    """
    Mark an invoice as sent.

    method: 'manual' (just mark sent) or 'email' (send via email provider)
    """
    try:
        repo = _repo()
        iid = _uuid.UUID(invoice_id) if _is_uuid(invoice_id) else None

        if not iid:
            inv = await repo.get_by_number(invoice_id)
            if not inv:
                return json.dumps({"success": False, "error": "Invoice not found"})
            iid = inv["id"]
        else:
            inv = await repo.get_by_id(iid)
            if not inv:
                return json.dumps({"success": False, "error": "Invoice not found"})

        now = datetime.now(timezone.utc)
        await repo.update_status(iid, "sent", sent_at=now, sent_via=method)

        # Send email if requested
        if method == "email" and inv.get("customer_email"):
            try:
                from ..services.email_provider import get_email_provider
                from ..templates.email.invoice import render_invoice_html, render_invoice_text
                email_provider = get_email_provider()

                html_body = render_invoice_html(inv)
                text_body = render_invoice_text(inv)

                await email_provider.send(
                    to=[inv["customer_email"]],
                    subject=f"Invoice {inv['invoice_number']} - ${inv['total_amount']:.2f}",
                    body=text_body,
                    html=html_body,
                )
                logger.info("Invoice email sent to %s for %s", inv["customer_email"], inv["invoice_number"])
            except Exception as e:
                logger.error("Failed to send invoice email: %s", e)
                return json.dumps({
                    "success": True, "status": "sent",
                    "email_sent": False, "email_error": str(e),
                    "invoice_number": inv["invoice_number"],
                }, default=str)

        # CRM log
        contact_id = inv.get("contact_id")
        await _log_crm(
            str(contact_id) if contact_id else None, "invoice",
            f"Invoice {inv['invoice_number']} sent via {method}",
        )

        return json.dumps({
            "success": True, "status": "sent",
            "email_sent": method == "email",
            "invoice_number": inv["invoice_number"],
        }, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "send_invoice", success=False)


# ---------------------------------------------------------------------------
# Tool: record_payment
# ---------------------------------------------------------------------------


async def _record_customer_payment_with_service(
    *,
    service: Any,
    contact_id: str,
    payer_name: str,
    total_amount_cents: int,
    payment_method: str,
    allocations: list[CustomerPaymentAllocation],
    idempotency_key: str,
    reference: Optional[str] = None,
    notes: Optional[str] = None,
    payment_date: Optional[str] = None,
) -> str:
    try:
        if (
            isinstance(total_amount_cents, bool)
            or not isinstance(total_amount_cents, int)
            or total_amount_cents <= 0
        ):
            raise ValueError("total_amount_cents must be a positive integer")
        normalized_payer = payer_name.strip()
        if not normalized_payer or len(normalized_payer) > 256:
            raise ValueError("payer_name must contain 1 to 256 characters")
        normalized_key = idempotency_key.strip()
        if not normalized_key or len(normalized_key) > 128:
            raise ValueError("idempotency_key must contain 1 to 128 characters")
        if reference is not None and len(reference) > 256:
            raise ValueError("reference must contain at most 256 characters")
        if not 1 <= len(allocations) <= 100:
            raise ValueError("allocations must contain 1 to 100 items")

        normalized_allocations = []
        for item in allocations:
            allocation = (
                item
                if isinstance(item, CustomerPaymentAllocation)
                else CustomerPaymentAllocation.model_validate(item)
            )
            normalized_allocations.append(
                {
                    "invoice_id": _uuid.UUID(allocation.invoice_id),
                    "amount": Decimal(allocation.amount_cents) / Decimal(100),
                }
            )

        payment = await service.create_payment(
            contact_id=_uuid.UUID(contact_id),
            payer_name=normalized_payer,
            total_amount=Decimal(total_amount_cents) / Decimal(100),
            payment_method=payment_method,
            received_date=(
                date.fromisoformat(payment_date) if payment_date else date.today()
            ),
            allocations=normalized_allocations,
            idempotency_key=normalized_key,
            reference=reference,
            notes=notes,
            recorded_by="atlas-invoicing-mcp",
            source="invoicing_mcp",
        )
        # Keep the long-lived MCP payment response stable while EOM adds its
        # provider-only check metadata in a later, separately deployed slice.
        mcp_payment = {
            key: value
            for key, value in payment.items()
            if key not in {"check_date", "received_through"}
        }
        return json.dumps({"success": True, "payment": mcp_payment}, default=str)
    except Exception as exc:
        logger.warning("record_customer_payment rejected: %s", exc)
        return json.dumps({"success": False, "error": str(exc)})


@mcp.tool()
async def record_customer_payment(
    contact_id: str,
    payer_name: Annotated[str, Field(min_length=1, max_length=256)],
    total_amount_cents: PositiveCents,
    payment_method: Literal["check", "ach", "square"],
    allocations: Annotated[
        list[CustomerPaymentAllocation], Field(min_length=1, max_length=100)
    ],
    idempotency_key: Annotated[str, Field(min_length=1, max_length=128)],
    reference: Annotated[Optional[str], Field(max_length=256)] = None,
    notes: Optional[str] = None,
    payment_date: Optional[str] = None,
) -> str:
    """Record one check, ACH, or Square receipt across multiple invoices.

    allocations is a list of {"invoice_id": UUID, "amount_cents": integer}.
    Atlas validates that every invoice belongs to contact_id and leaves any
    remainder unapplied. ACH and Square entries are recorded as already cleared.
    """
    from ..services.receivables import get_receivables_service

    return await _record_customer_payment_with_service(
        service=get_receivables_service(),
        contact_id=contact_id,
        payer_name=payer_name,
        total_amount_cents=total_amount_cents,
        payment_method=payment_method,
        allocations=allocations,
        idempotency_key=idempotency_key,
        reference=reference,
        notes=notes,
        payment_date=payment_date,
    )


async def _record_payment_with_dependencies(
    *,
    repo: Any,
    crm_logger: Any,
    invoice_id: str,
    amount: float,
    payment_method: str = "other",
    reference: Optional[str] = None,
    notes: Optional[str] = None,
    payment_date: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> str:
    normalized_idempotency_key = None
    if idempotency_key is not None:
        normalized_idempotency_key = idempotency_key.strip()
        if not normalized_idempotency_key or len(normalized_idempotency_key) > 128:
            message = "idempotency_key must contain 1 to 128 characters"
            logger.warning("record_payment rejected: %s", message)
            return json.dumps({"success": False, "error": message})

    write_started = False
    try:
        # Resolve invoice by UUID or number
        if _is_uuid(invoice_id):
            iid = _uuid.UUID(invoice_id)
            inv = await repo.get_by_id(iid)
        else:
            inv = await repo.get_by_number(invoice_id)
            iid = inv["id"] if inv else None

        if not inv:
            return json.dumps({"success": False, "error": "Invoice not found"})

        pd = date.fromisoformat(payment_date) if payment_date else None

        # From here an outage may have recorded the payment. Without a key a
        # repeat records it again, so it must not be offered a retry (E4).
        write_started = True
        payment_outcome = await repo.record_payment_with_outcome(
            invoice_id=iid,
            amount=amount,
            payment_method=payment_method,
            payment_date=pd,
            reference=reference,
            notes=notes,
            idempotency_key=normalized_idempotency_key,
        )
        payment = payment_outcome.payment

        # Refresh invoice to get updated status. The payment is committed, so
        # an outage here must not fail the call and invite a repeat (E4).
        try:
            updated_inv = await repo.get_by_id(iid)
        except Exception as refresh_exc:
            if not is_database_unavailable_error(refresh_exc):
                raise
            logger.warning(
                "record_payment: payment recorded; invoice re-read unavailable (%s)",
                type(refresh_exc).__name__,
            )
            updated_inv = None

        # The receipt transaction owns replay classification, so a retry does
        # not duplicate this secondary customer-history side effect.
        if not payment_outcome.replayed:
            contact_id = inv.get("contact_id")
            ref_text = f" ({reference})" if reference else ""
            await crm_logger(
                str(contact_id) if contact_id else None,
                "invoice",
                f"Payment ${amount:.2f} on {inv['invoice_number']} via {payment_method}{ref_text}",
            )

        return json.dumps({
            "success": True,
            "payment": payment,
            "invoice_status": updated_inv["status"] if updated_inv else "unknown",
            "amount_due": updated_inv["amount_due"] if updated_inv else None,
        }, default=str)
    except Exception as exc:
        return _tool_failure_json(
            exc,
            "record_payment",
            repeat_would_duplicate=write_started and normalized_idempotency_key is None,
            success=False,
        )


@mcp.tool()
async def record_payment(
    invoice_id: str,
    amount: float,
    payment_method: str = "other",
    reference: Optional[str] = None,
    notes: Optional[str] = None,
    payment_date: Optional[str] = None,
    idempotency_key: Annotated[
        Optional[str], Field(min_length=1, max_length=128)
    ] = None,
) -> str:
    """
    Record a manual payment on an invoice. Auto-updates status to partial/paid.

    payment_method: cash | check | card | zelle | venmo | other
    reference: check number, transaction ID, etc.
    payment_date: ISO date (YYYY-MM-DD), defaults to today
    idempotency_key: supply a unique operation key on the first call and reuse it
        when retrying the same payment. Calls without a key remain compatible but
        are treated as distinct receipts.
    """
    return await _record_payment_with_dependencies(
        repo=_repo(),
        crm_logger=_log_crm,
        invoice_id=invoice_id,
        amount=amount,
        payment_method=payment_method,
        reference=reference,
        notes=notes,
        payment_date=payment_date,
        idempotency_key=idempotency_key,
    )


# ---------------------------------------------------------------------------
# Tool: mark_void
# ---------------------------------------------------------------------------

@mcp.tool()
async def mark_void(invoice_id: str, reason: str = "") -> str:
    """
    Void/cancel an invoice. Provide a reason for the void.
    """
    try:
        repo = _repo()
        if _is_uuid(invoice_id):
            iid = _uuid.UUID(invoice_id)
            inv = await repo.get_by_id(iid)
        else:
            inv = await repo.get_by_number(invoice_id)
            iid = inv["id"] if inv else None

        if not inv:
            return json.dumps({"success": False, "error": "Invoice not found"})

        now = datetime.now(timezone.utc)
        await repo.update_status(iid, "void", voided_at=now, void_reason=reason)

        # CRM log
        contact_id = inv.get("contact_id")
        await _log_crm(
            str(contact_id) if contact_id else None, "invoice",
            f"Invoice {inv['invoice_number']} voided: {reason}",
        )

        return json.dumps({"success": True, "invoice_number": inv["invoice_number"], "status": "void"})
    except Exception as exc:
        return _tool_failure_json(exc, "mark_void", success=False)


# ---------------------------------------------------------------------------
# Tool: restore_voided_invoice
# ---------------------------------------------------------------------------

def _sent_evidence_transport() -> Any:
    """The Gmail transport restore reads Sent evidence through.

    Gmail is an external service; this is the one seam tests replace.
    """
    from ..tools.gmail import get_gmail_transport

    return get_gmail_transport()


def _restore_refused(code: str, message: str) -> str:
    return json.dumps({"success": False, "code": code, "error": message})


async def _restore_voided_invoice_with_dependencies(
    *,
    repo: Any,
    transport: Any,
    crm_logger: Any,
    invoice_id: str,
    gmail_message_id: str,
    reason: str,
    idempotency_key: str,
    line_items: Any = None,
) -> str:
    from ..storage.repositories.invoice import InvoiceRestoreError
    from ..tools.gmail import GmailSentMessageLookupError

    reason_text = (reason or "").strip()
    if not reason_text or len(reason_text) > 1000:
        return _restore_refused("invalid_request", "reason must contain 1 to 1000 characters")
    key = (idempotency_key or "").strip()
    if not key or len(key) > 128:
        return _restore_refused(
            "invalid_request", "idempotency_key must contain 1 to 128 characters"
        )
    message_id = (gmail_message_id or "").strip()
    if not message_id:
        return _restore_refused("invalid_request", "gmail_message_id is required")
    items: Optional[list[dict]] = None
    if line_items is not None and line_items != "":
        items, items_error = _admit_line_items(line_items)
        if items_error:
            return _restore_refused("invalid_line_items", items_error)
        if not items:
            # Corrected lines replace every line; none would zero a sent invoice.
            return _restore_refused(
                "invalid_line_items", "Invalid line_items: a correction needs at least one line"
            )

    try:
        if _is_uuid(invoice_id):
            iid = _uuid.UUID(invoice_id)
            inv = await repo.get_by_id(iid)
        else:
            inv = await repo.get_by_number(invoice_id)
            iid = inv["id"] if inv else None
    except Exception as exc:
        return _tool_failure_json(exc, "restore_voided_invoice lookup", success=False)
    if not inv:
        return _restore_refused("not_found", "Invoice not found")

    # Any failure to read the message is "no evidence": fail closed.
    try:
        evidence = await transport.get_sent_message_evidence(message_id)
    except GmailSentMessageLookupError as exc:
        return _restore_refused("no_sent_evidence", f"No usable Sent-mail evidence: {exc}")
    except Exception as exc:
        logger.warning(
            "restore_voided_invoice Sent lookup failed: %s", type(exc).__name__
        )
        return _restore_refused(
            "no_sent_evidence", "No usable Sent-mail evidence: the Gmail lookup failed"
        )

    try:
        outcome = await repo.restore_voided_invoice(
            iid,
            evidence=evidence,
            reason=reason_text,
            idempotency_key=key,
            line_items=items,
        )
    except InvoiceRestoreError as exc:
        return _restore_refused(exc.code, str(exc))
    except Exception as exc:
        return _tool_failure_json(exc, "restore_voided_invoice", success=False)

    invoice = outcome.invoice
    if not outcome.replayed:
        contact_id = invoice.get("contact_id")
        await crm_logger(
            str(contact_id) if contact_id else None,
            "invoice",
            f"Invoice {invoice['invoice_number']} restored from void: {reason_text}",
        )
    return json.dumps(
        {
            "success": True,
            "replayed": outcome.replayed,
            "invoice_number": invoice["invoice_number"],
            "status": invoice["status"],
            "sent_at": invoice.get("sent_at"),
            "total_amount": invoice.get("total_amount"),
            "amount_due": invoice.get("amount_due"),
            "matched_in": outcome.entry["evidence"]["matched_in"],
            "recipient_matches_customer": outcome.entry["evidence"][
                "recipient_matches_customer"
            ],
        },
        default=str,
    )


@mcp.tool()
async def restore_voided_invoice(
    invoice_id: str,
    gmail_message_id: Annotated[str, Field(min_length=1, max_length=256)],
    reason: Annotated[str, Field(min_length=1, max_length=1000)],
    idempotency_key: Annotated[str, Field(min_length=1, max_length=128)],
    line_items: Optional[Union[InvoiceLineItems, str]] = None,
) -> str:
    """
    Restore an invoice that was voided by mistake after it had been emailed.

    gmail_message_id: the Gmail id of the Sent message that delivered the
        invoice. The message must be in Sent and name the invoice number in
        its subject or an attachment file name; its send time becomes sent_at.
    reason: why the void was wrong (kept in the invoice's audit history).
    idempotency_key: reuse it when retrying the same restore.
    line_items: optional corrected lines, for an invoice whose amount was
        corrected and re-sent; same shape as update_invoice.

    The invoice comes back as sent, overdue, partial or paid from its due date
    and payments. Refused, with nothing changed, when the invoice is not void,
    the evidence does not check out, or another live invoice already bills
    the same customer for the same period. Sends no email.
    """
    return await _restore_voided_invoice_with_dependencies(
        repo=_repo(),
        transport=_sent_evidence_transport(),
        crm_logger=_log_crm,
        invoice_id=invoice_id,
        gmail_message_id=gmail_message_id,
        reason=reason,
        idempotency_key=idempotency_key,
        line_items=line_items,
    )


# ---------------------------------------------------------------------------
# Tool: customer_balance
# ---------------------------------------------------------------------------

@mcp.tool()
async def customer_balance(
    contact_id: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
) -> str:
    """
    Get outstanding balance for a customer.

    Provide contact_id (UUID), phone, or email to identify the customer.
    outstanding_balance is what the customer owes now, the same figure
    receivables_summary reports for them; for every customer at once, call
    receivables_summary. If the phone or email matches more
    than one customer, the answer is ambiguous_customer with candidates: call
    again with the right contact_id.
    """
    try:
        resolution = await _resolve_contact_id(contact_id, phone, email)
        refusal = _customer_lookup_refusal(resolution)
        if refusal is not None:
            return refusal
        balance = await _repo().get_customer_balance(_uuid.UUID(resolution.contact_id))
        as_of = balance.pop("as_of")
        return json.dumps({"found": True, "as_of": as_of, "balance": balance}, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "customer_balance", found=False, balance=None)


# ---------------------------------------------------------------------------
# Tool: receivables_summary
# ---------------------------------------------------------------------------

@mcp.tool()
async def receivables_summary(
    cursor: Optional[str] = None,
    limit: SummaryLimit = 50,
) -> str:
    """
    For any question about what is owed, call this first. Do not add up
    invoice lists yourself.

    Returns what every customer owes as of today: total_owed, total_overdue,
    total_current, the aging buckets, and one row per customer that owes,
    largest first. The totals cover every open receivable, not only the
    customers on this page, so trust them as given. While has_more is true,
    call again with next_cursor for more customers; if you need a complete
    customer list, re-ask from the start rather than mixing old pages.

    Draft invoices are not owed and are not here: use list_pending_drafts for
    drafts. Use search_invoices with a row's contact_id and status open for
    that customer's invoices.
    """
    arguments, error = _admit_arguments(receivables_summary, {"cursor": cursor, "limit": limit})
    if error is not None:
        return error
    try:
        fingerprint = _query_fingerprint(_SUMMARY_CURSOR_KIND, {})
        after = None
        if arguments.cursor is not None:
            try:
                after = _summary_cursor_position(arguments.cursor, fingerprint)
            except _InvalidCursor as exc:
                return _refusal_json("invalid_argument", f"cursor: {exc}")
        summary = await _repo().receivables_summary(limit=arguments.limit, after=after)
        next_cursor = None
        if summary.next_after is not None:
            owed, contact_key, name_key = summary.next_after
            next_cursor = _encode_cursor(
                _SUMMARY_CURSOR_KIND, fingerprint, [str(owed), contact_key, name_key]
            )
        warnings = []
        if summary.unknown_status_count:
            warnings.append(
                f"{summary.unknown_status_count} invoice(s) with an unrecognized "
                "status were left out of every total."
            )
        return json.dumps(
            {
                "as_of": summary.as_of.isoformat(),
                **summary.totals,
                "aging": summary.aging,
                "customers": summary.customers,
                "returned": len(summary.customers),
                "total_matching": summary.total_matching,
                "has_more": summary.has_more,
                "next_cursor": next_cursor,
                "warnings": warnings,
            }
        )
    except Exception as exc:
        return _tool_failure_json(exc, "receivables_summary", customers=[])


# ---------------------------------------------------------------------------
# Tool: payment_history
# ---------------------------------------------------------------------------

@mcp.tool()
async def payment_history(
    contact_id: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
) -> str:
    """
    Get how a customer has paid: total invoices, on-time count, late count,
    average days to pay, and outstanding_balance.

    Provide contact_id (UUID), phone, or email. Use customer_balance for what
    one customer owes now, and receivables_summary for what everyone owes. If
    the phone or email matches more than one customer, the answer is
    ambiguous_customer with candidates: call again with the right contact_id.
    """
    try:
        resolution = await _resolve_contact_id(contact_id, phone, email)
        refusal = _customer_lookup_refusal(resolution)
        if refusal is not None:
            return refusal
        behavior = await _repo().get_payment_behavior(_uuid.UUID(resolution.contact_id))
        return json.dumps({"found": True, "behavior": behavior}, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "payment_history", found=False, behavior=None)


# ---------------------------------------------------------------------------
# Tool: create_service
# ---------------------------------------------------------------------------

@mcp.tool()
async def create_service(
    service_name: str,
    rate: float,
    calendar_keyword: str,
    contact_id: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
    rate_label: str = "Per Visit",
    tax_rate: float = 0.0,
    calendar_id: Optional[str] = None,
    start_date: Optional[str] = None,
    notes: Optional[str] = None,
) -> str:
    """
    Create a recurring service agreement for a customer.

    Links a CRM contact to a calendar keyword for monthly auto-invoicing.
    The keyword is matched against calendar event summaries (case-insensitive).

    contact_id: UUID of CRM contact (auto-resolved from phone/email if omitted)
    rate: per-visit charge
    calendar_keyword: substring to match in calendar event summaries (e.g. "Smith")
    calendar_id: specific Google Calendar ID (omit for primary calendar)
    start_date: ISO date (YYYY-MM-DD), defaults to today
    """
    if not service_name or not service_name.strip():
        return json.dumps({"success": False, "error": "service_name is required"})
    if not calendar_keyword or not calendar_keyword.strip():
        return json.dumps({"success": False, "error": "calendar_keyword is required"})

    try:
        resolution = await _resolve_contact_id(contact_id, phone, email)
    except Exception as exc:
        return _tool_failure_json(exc, "create_service", success=False)
    if resolution.status == "unavailable":
        return _database_unavailable_json()
    if resolution.status == "ambiguous":
        return _ambiguous_customer_json(resolution, success=False)
    if resolution.status != "resolved":
        return json.dumps(
            {
                "success": False,
                "error": "Customer not found. Provide contact_id, phone, or email.",
                "error_code": "customer_not_found",
                "retryable": False,
            }
        )
    resolved = resolution.contact_id

    from ..storage.repositories.customer_service import get_customer_service_repo
    repo = get_customer_service_repo()

    sd = date.fromisoformat(start_date) if start_date else None

    try:
        service = await repo.create(
            contact_id=_uuid.UUID(resolved),
            service_name=service_name,
            rate=rate,
            calendar_keyword=calendar_keyword,
            rate_label=rate_label,
            tax_rate=tax_rate,
            calendar_id=calendar_id,
            start_date=sd,
            notes=notes,
        )

        await _log_crm(
            resolved, "service",
            f"Service agreement created: {service_name} @ ${rate:.2f}/{rate_label}",
        )

        return json.dumps({"success": True, "service": service}, default=str)
    except Exception as exc:
        # As for create_invoice: an outage here may have saved the service (E4).
        return _tool_failure_json(exc, "create_service", repeat_would_duplicate=True, success=False)


# ---------------------------------------------------------------------------
# Tool: list_services
# ---------------------------------------------------------------------------

@mcp.tool()
async def list_services(
    contact_id: Optional[str] = None,
    status: Optional[str] = None,
) -> str:
    """
    List customer service agreements (recurring work and its rate), not
    invoices: use list_invoices or search_invoices for invoices.

    The two service dates are the monthly invoice run's record, not proof
    of an invoice. The run on the 1st of each month bills the month before.
      last_invoiced_at -- the last day of the latest month the run
        recorded as billed for this service; null if it has recorded none.
      next_invoice_date -- the first day of the month after that, the next
        month the run would bill. When every finished month was billed and
        recorded, it is the first day of the current month.
    The dates never move backward: billing an older month leaves a later
    record in place. The run records a month right after creating its
    invoice. If that record fails, the run reports it, and the dates stay
    behind until a rerun of that month, or a later billed month, records it.
    A month the run skips moves neither date. A Per Hour or Per Visit
    service is billed only for months with matching calendar events, and
    the run skips a service with auto_invoice off or not active, and a
    month already invoiced another way.
    So a next_invoice_date before the first day of the current month, or a
    null last_invoiced_at, says only that the run recorded no billing for
    some finished month. Whether that month was invoiced is answered by the
    customer's invoices (search_invoices with the service's contact_id),
    never by these dates alone.

    contact_id: filter by CRM contact UUID
    status: filter by status (active, paused, cancelled). Default: active only.
    """
    from ..storage.repositories.customer_service import get_customer_service_repo
    repo = get_customer_service_repo()

    try:
        if contact_id and _is_uuid(contact_id):
            services = await repo.get_by_contact(_uuid.UUID(contact_id))
            if status:
                services = [s for s in services if s["status"] == status]
        else:
            services = await repo.list_active()
            if status and status != "active":
                services = await repo.list_by_status(status)

        return json.dumps({"services": services, "count": len(services)}, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "list_services", services=[], count=0)


# ---------------------------------------------------------------------------
# Tool: get_service
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_service(service_id: str) -> str:
    """
    Get one customer service agreement by its UUID, as returned by
    list_services. Its fields mean what list_services says, including
    last_invoiced_at and next_invoice_date. For an invoice, use get_invoice.
    """
    if not _is_uuid(service_id):
        return json.dumps({"found": False, "error": "Invalid UUID"})

    from ..storage.repositories.customer_service import get_customer_service_repo
    repo = get_customer_service_repo()

    try:
        svc = await repo.get_by_id(_uuid.UUID(service_id))
        if svc is None:
            return json.dumps({"found": False, "service": None})
        return json.dumps({"found": True, "service": svc}, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "get_service", found=False)


# ---------------------------------------------------------------------------
# Tool: update_service
# ---------------------------------------------------------------------------

@mcp.tool()
async def update_service(
    service_id: str,
    service_name: Optional[str] = None,
    rate: Optional[float] = None,
    calendar_keyword: Optional[str] = None,
    rate_label: Optional[str] = None,
    tax_rate: Optional[float] = None,
    notes: Optional[str] = None,
) -> str:
    """
    Update a customer service agreement. Only active/paused services can be edited.
    """
    if not _is_uuid(service_id):
        return json.dumps({"success": False, "error": "Invalid UUID"})

    from ..storage.repositories.customer_service import get_customer_service_repo
    repo = get_customer_service_repo()

    fields = {}
    if service_name is not None:
        fields["service_name"] = service_name
    if rate is not None:
        fields["rate"] = rate
    if calendar_keyword is not None:
        fields["calendar_keyword"] = calendar_keyword
    if rate_label is not None:
        fields["rate_label"] = rate_label
    if tax_rate is not None:
        fields["tax_rate"] = tax_rate
    if notes is not None:
        fields["notes"] = notes

    if not fields:
        return json.dumps({"success": False, "error": "No fields to update"})

    try:
        updated = await repo.update(_uuid.UUID(service_id), **fields)
        if updated is None:
            return json.dumps({"success": False, "error": "Service not found or not editable (must be active/paused)"})

        # CRM log
        contact_id = updated.get("contact_id")
        changes = ", ".join(f"{k}={v}" for k, v in fields.items())
        await _log_crm(
            str(contact_id) if contact_id else None, "service",
            f"Service {updated['service_name']} updated: {changes}",
        )

        return json.dumps({"success": True, "service": updated}, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "update_service", success=False)


# ---------------------------------------------------------------------------
# Tool: set_service_status
# ---------------------------------------------------------------------------

@mcp.tool()
async def set_service_status(
    service_id: str,
    status: str,
) -> str:
    """
    Set service agreement status.

    status: active | paused | cancelled
    """
    if not _is_uuid(service_id):
        return json.dumps({"success": False, "error": "Invalid UUID"})

    if status not in ("active", "paused", "cancelled"):
        return json.dumps({"success": False, "error": "Status must be active, paused, or cancelled"})

    from ..storage.repositories.customer_service import get_customer_service_repo
    repo = get_customer_service_repo()

    try:
        svc = await repo.get_by_id(_uuid.UUID(service_id))
        if svc is None:
            return json.dumps({"success": False, "error": "Service not found"})

        await repo.update_status(_uuid.UUID(service_id), status)

        # CRM log
        contact_id = svc.get("contact_id")
        await _log_crm(
            str(contact_id) if contact_id else None, "service",
            f"Service {svc['service_name']} status changed to {status}",
        )

        return json.dumps({"success": True, "service_id": service_id, "status": status})
    except Exception as exc:
        return _tool_failure_json(exc, "set_service_status", success=False)


# ---------------------------------------------------------------------------
# Tool: search_invoices
# ---------------------------------------------------------------------------

@mcp.tool()
async def search_invoices(
    keyword: Optional[str] = None,
    status: Optional[InvoiceStatusFilter] = None,
    contact_id: Optional[UUID] = None,
    from_date: Optional[IsoDate] = None,
    to_date: Optional[IsoDate] = None,
    business_context_id: Optional[str] = None,
    include_test: bool = False,
    cursor: Optional[str] = None,
    limit: InvoiceListLimit = 25,
) -> str:
    """
    Search invoices, newest first. Use for keyword or date range; otherwise
    list_invoices runs the same query.

    keyword: matches invoice number, customer name or notes.
    from_date / to_date: ISO dates (YYYY-MM-DD) bounding issue_date.
    status: draft | sent | partial | overdue | paid | void, or open (sent,
    partial or overdue). contact_id: the customer's CRM UUID.

    Rows are compact; call get_invoice for line items and payments. To add up
    what is owed, sum amount_owed (0 unless payment_state is unpaid or
    partial), never total_amount. total_matching counts every matching
    invoice; while has_more is true, call again with next_cursor and the same
    filters for the next page. Test fixtures are hidden unless include_test is
    true.
    """
    arguments, error = _admit_arguments(search_invoices, {
        "keyword": keyword,
        "status": status,
        "contact_id": contact_id,
        "from_date": from_date,
        "to_date": to_date,
        "business_context_id": business_context_id,
        "include_test": include_test,
        "cursor": cursor,
        "limit": limit,
    })
    if error is not None:
        return error
    try:
        return await _invoice_list_json(
            status=arguments.status,
            contact_id=arguments.contact_id,
            business_context_id=arguments.business_context_id,
            keyword=arguments.keyword,
            from_date=arguments.from_date,
            to_date=arguments.to_date,
            include_test=arguments.include_test,
            cursor=arguments.cursor,
            limit=arguments.limit,
        )
    except Exception as exc:
        return _tool_failure_json(exc, "search_invoices", invoices=[])


# ---------------------------------------------------------------------------
# Tool: list_pending_drafts
# ---------------------------------------------------------------------------

def _annotate_draft(inv: dict) -> dict:
    """Compute blockers and warnings for a draft invoice.

    Blockers mirror the gates in approve_and_send -- the invoice will NOT be
    mailed while any blocker is set. Warnings are sendable but flagged for
    human review.
    """
    meta = inv.get("metadata") or {}
    if not isinstance(meta, dict):
        meta = {}

    blockers: list[str] = []
    warnings: list[str] = []

    if meta.get("needs_hours"):
        blockers.append(_BLOCKER_NEEDS_HOURS)
    if not inv.get("customer_email"):
        blockers.append(_BLOCKER_NO_EMAIL)

    # subtotal_zero is expected when needs_hours is set (Per Hour placeholders);
    # only flag it for non-needs_hours drafts where $0 is genuinely odd.
    total = inv.get("total_amount")
    try:
        total_val = float(total) if total is not None else 0.0
    except (TypeError, ValueError):
        total_val = 0.0
    if total_val == 0.0 and not meta.get("needs_hours"):
        warnings.append(_WARNING_SUBTOTAL_ZERO)

    if not inv.get("contact_id"):
        warnings.append(_WARNING_NO_CONTACT)

    return {
        "invoice_number": inv.get("invoice_number"),
        "invoice_id": str(inv["id"]) if inv.get("id") else None,
        "customer_name": inv.get("customer_name"),
        "customer_email": inv.get("customer_email"),
        "total_amount": total_val,
        "issue_date": inv.get("issue_date"),
        "due_date": inv.get("due_date"),
        "blockers": blockers,
        "warnings": warnings,
        "send_safe": len(blockers) == 0,
        "is_test": inv["is_test"],
    }


@mcp.tool()
async def list_pending_drafts(
    contact_id: Optional[UUID] = None,
    business_context_id: Optional[str] = None,
    only_blocked: bool = False,
    limit: DraftListLimit = 100,
) -> str:
    """
    List draft invoices, newest first, with the review flags each draft
    carries before it is sent. Drafts are not owed yet.

    Each draft carries two lists:
      blockers -- what stops the draft from being sent (needs_hours, no_email)
      warnings -- it can be sent but is worth a glance (subtotal_zero,
        no_contact_id)
    Test drafts are listed too, flagged is_test, because sending would mail
    them.

    contact_id: the customer's CRM UUID. only_blocked: only drafts with at
    least one blocker. summary and total_matching cover every matching draft;
    has_more is true when more drafts match than limit returned.
    """
    arguments, error = _admit_arguments(list_pending_drafts, {
        "contact_id": contact_id,
        "business_context_id": business_context_id,
        "only_blocked": only_blocked,
        "limit": limit,
    })
    if error is not None:
        return error
    try:
        not_found = await _unknown_contact_json(arguments.contact_id)
        if not_found is not None:
            return not_found
        invoices = await _repo().list_draft_invoices(
            contact_id=arguments.contact_id,
            business_context_id=arguments.business_context_id,
        )
        annotated = [_annotate_draft(i) for i in invoices]

        if arguments.only_blocked:
            annotated = [d for d in annotated if d["blockers"]]

        summary = {
            "total_drafts": len(annotated),
            "send_safe": sum(1 for d in annotated if d["send_safe"]),
            "blocked": sum(1 for d in annotated if d["blockers"]),
            "by_blocker": {},
            "by_warning": {},
        }
        for d in annotated:
            for code in d["blockers"]:
                summary["by_blocker"][code] = summary["by_blocker"].get(code, 0) + 1
            for code in d["warnings"]:
                summary["by_warning"][code] = summary["by_warning"].get(code, 0) + 1

        page = annotated[: arguments.limit]
        return json.dumps(
            {
                "drafts": page,
                "summary": summary,
                "returned": len(page),
                "total_matching": len(annotated),
                "has_more": len(annotated) > len(page),
            },
            default=str,
        )
    except Exception as exc:
        return _tool_failure_json(exc, "list_pending_drafts", drafts=[], summary={})


# ---------------------------------------------------------------------------
# Tool: approve_and_send
# ---------------------------------------------------------------------------

# The largest explicit selection one call will resolve; the omitted-argument
# path already stops at this many drafts, so a selection cannot do more work
# than "every draft" does. Checked before any repository lookup.
APPROVE_AND_SEND_MAX_SELECTION = 200


@mcp.tool()
async def approve_and_send(
    # Deliberately not Optional: the published schema then has no null branch,
    # so an explicit JSON null is rejected at the MCP boundary and only a
    # genuinely omitted argument reaches the "every matching draft" path.
    invoice_ids: Union[str, list[str]] = None,  # type: ignore[assignment]
    status_filter: str = "draft",
    dry_run: bool = False,
    note: Optional[str] = None,
) -> str:
    """
    Approve draft invoices: generate PDFs, email with attachment, mark as sent.

    invoice_ids: a list of invoice numbers or UUIDs, or a JSON array string
                 (e.g. ["INV-2026-0014"] or '["INV-2026-0014"]').
                 If omitted, processes ALL invoices matching status_filter;
                 an explicit null is rejected. At most 200 references per
                 call; the same invoice given twice (by number and by UUID)
                 is sent once.
    status_filter: only process invoices with this status (default: draft)
    dry_run: if true, list what would be sent without actually sending
    note: optional line placed above the standard body, for one-off context
          such as explaining a resend. Omitted entirely when not supplied.

    Returns a summary of processed invoices.
    """
    repo = _repo()

    # Resolve which invoices to process
    invoices_to_send: list[dict] = []

    # An explicit selection -- including an empty one -- never widens into
    # "every invoice matching status_filter"; only an omitted argument does.
    if invoice_ids is not None:
        if isinstance(invoice_ids, str):
            try:
                ids = json.loads(invoice_ids)
            except json.JSONDecodeError:
                return json.dumps({"success": False, "error": "Invalid invoice_ids JSON"})
        else:
            ids = invoice_ids
        if not isinstance(ids, list) or not all(isinstance(ref, str) for ref in ids):
            return json.dumps({
                "success": False,
                "error": "invoice_ids must be a list of invoice numbers or UUIDs",
            })
        if not ids:
            return json.dumps({"success": True, "message": "No invoices selected", "processed": 0})
        if len(ids) > APPROVE_AND_SEND_MAX_SELECTION:
            return json.dumps({
                "success": False,
                "error": (
                    f"invoice_ids has {len(ids)} entries; at most "
                    f"{APPROVE_AND_SEND_MAX_SELECTION} per call"
                ),
            })

        seen_refs: set[str] = set()
        seen_invoice_ids: set[str] = set()
        for inv_ref in ids:
            inv_ref = str(inv_ref).strip()
            if inv_ref in seen_refs:
                logger.warning("approve_and_send: duplicate invoice %s, skipping", inv_ref)
                continue
            seen_refs.add(inv_ref)
            if _is_uuid(inv_ref):
                inv = await repo.get_by_id(_uuid.UUID(inv_ref))
            else:
                inv = await repo.get_by_number(inv_ref)
            if not inv:
                logger.warning("approve_and_send: invoice %s not found, skipping", inv_ref)
                continue
            # The same invoice can be named twice through different valid
            # references (its number and its UUID); send it once.
            resolved_id = str(inv["id"])
            if resolved_id in seen_invoice_ids:
                logger.warning("approve_and_send: %s resolves to an already selected invoice, skipping", inv_ref)
                continue
            seen_invoice_ids.add(resolved_id)
            invoices_to_send.append(inv)
    else:
        invoices_to_send = await repo.search(status=status_filter, limit=200)

    if not invoices_to_send:
        return json.dumps({"success": True, "message": f"No {status_filter} invoices found", "processed": 0})

    results = {
        "processed": 0,
        "sent": 0,
        "skipped": 0,
        "errors": [],
        "details": [],
    }

    for inv in invoices_to_send:
        inv_num = inv["invoice_number"]
        customer_name = inv.get("customer_name", "Customer")
        customer_email = inv.get("customer_email")

        if inv.get("status") != "draft":
            results["skipped"] += 1
            results["details"].append({"invoice": inv_num, "status": "skipped", "reason": f"status is {inv.get('status')}, expected draft"})
            continue

        # Refuse to send drafts flagged as awaiting hours (Per Hour placeholders
        # generated by monthly_invoice_generation start with quantity=0 and a
        # metadata.needs_hours flag; user must update_invoice with real hours
        # to clear the flag before approve_and_send will mail them).
        # This check runs before the email check so the user sees the real
        # blocker -- adding an email won't make a $0 placeholder safe to send.
        inv_meta = inv.get("metadata") or {}
        if isinstance(inv_meta, dict) and inv_meta.get("needs_hours"):
            results["skipped"] += 1
            results["details"].append({
                "invoice": inv_num,
                "status": "skipped",
                "reason": "needs hours - update quantities via update_invoice before sending",
            })
            continue

        if not customer_email:
            results["skipped"] += 1
            results["details"].append({"invoice": inv_num, "status": "skipped", "reason": "no customer email"})
            continue

        if dry_run:
            results["details"].append({
                "invoice": inv_num,
                "customer": customer_name,
                "email": customer_email,
                "total": str(inv.get("total_amount", 0)),
                "status": "would_send",
            })
            results["processed"] += 1
            continue

        from ..config import settings
        from ..services.email_provider import get_email_provider
        from ..services.invoice_pdf import render_invoice_pdf
        from ..templates.email.invoice import BUSINESS_EMAIL, BUSINESS_NAME, BUSINESS_PHONE

        save_base = os.path.expanduser(settings.invoicing.auto_invoice_save_path)
        email_provider = get_email_provider()

        # Generate PDF
        try:
            pdf_bytes = render_invoice_pdf(inv)
        except Exception as e:
            logger.error("PDF generation failed for %s: %s", inv_num, e)
            results["errors"].append({"invoice": inv_num, "error": f"PDF failed: {e}"})
            continue

        # Save PDF to disk
        pdf_filename = f"{inv_num}.pdf"
        try:
            issue_date = inv.get("issue_date")
            if isinstance(issue_date, str):
                issue_date = date.fromisoformat(issue_date)
            year = issue_date.year if issue_date else date.today().year
            customer_folder = os.path.join(save_base, str(year), customer_name)
            os.makedirs(customer_folder, exist_ok=True)
            pdf_path = os.path.join(customer_folder, pdf_filename)
            with open(pdf_path, "wb") as f:
                f.write(pdf_bytes)
        except Exception as e:
            logger.warning("Failed to save PDF for %s: %s", inv_num, e)
            pdf_path = None

        # Send email with PDF attachment
        email_sent = False
        try:
            invoice_for = inv.get("invoice_for") or "services rendered"
            total_str = f"${float(inv.get('total_amount', 0)):,.2f}"
            due_date = inv.get("due_date", "")
            if isinstance(due_date, date):
                due_date = due_date.strftime("%m/%d/%Y")

            email_body = (
                (f"{note.strip()}\n\n" if note and note.strip() else "")
                + f"Please find attached invoice {inv_num} for {invoice_for}.\n\n"
                f"Amount Due: {total_str}\n"
                f"Due Date: {due_date}\n\n"
                f"Make all checks payable to {BUSINESS_NAME}.\n\n"
                f"Thank you for your business!\n\n"
                f"{BUSINESS_NAME}\n"
                f"{BUSINESS_PHONE}\n"
                f"{BUSINESS_EMAIL}"
            )

            attachments = [{
                "filename": pdf_filename,
                "mime_type": "application/pdf",
                "content": base64.b64encode(pdf_bytes).decode("ascii"),
            }]

            await email_provider.send(
                to=[customer_email],
                subject=f"Invoice {inv_num} - {BUSINESS_NAME} - {total_str}",
                body=email_body,
                attachments=attachments,
            )
            email_sent = True

            # Mark as sent
            now = datetime.now(timezone.utc)
            await repo.update_status(inv["id"], "sent", sent_at=now, sent_via="email")

            # CRM log
            contact_id = inv.get("contact_id")
            await _log_crm(
                str(contact_id) if contact_id else None, "invoice",
                f"Invoice {inv_num} approved and sent via email ({total_str})",
            )

            results["sent"] += 1
            results["details"].append({
                "invoice": inv_num,
                "customer": customer_name,
                "email": customer_email,
                "total": total_str,
                "status": "sent",
                "pdf_path": pdf_path,
            })
        except Exception as e:
            if email_sent:
                # Contract E4: the customer has the email, but the invoice is
                # still a draft, so a repeat would email it again.
                logger.error("Invoice %s was emailed but could not be marked sent: %s", inv_num, e)
                message = (
                    "The invoice email was sent, but the invoice could not be "
                    "marked sent. Do not send it again."
                )
                results["details"].append({
                    "invoice": inv_num,
                    "customer": customer_name,
                    "email": customer_email,
                    "status": "sent_unrecorded",
                    "email_sent": True,
                    "retryable": False,
                    "error": message,
                })
                results["errors"].append({"invoice": inv_num, "error": message})
            else:
                logger.error("Failed to send invoice %s: %s", inv_num, e)
                results["errors"].append({"invoice": inv_num, "error": str(e)})

        results["processed"] += 1

    results["success"] = True
    return json.dumps(results, default=str)


# ---------------------------------------------------------------------------
# Tool: export_invoice_pdf
# ---------------------------------------------------------------------------

@mcp.tool()
async def export_invoice_pdf(
    invoice_id: str,
    save_to_disk: bool = True,
) -> str:
    """
    Generate a PDF for an invoice and optionally save to disk.

    invoice_id: UUID or invoice number (e.g. INV-2026-0001)
    save_to_disk: save PDF to ~/Desktop/Atlas-Invoices/ (default: true)

    Returns the PDF file path and size.
    """
    try:
        repo = _repo()
        if _is_uuid(invoice_id):
            inv = await repo.get_by_id(_uuid.UUID(invoice_id))
        else:
            inv = await repo.get_by_number(invoice_id)

        if not inv:
            return json.dumps({"success": False, "error": "Invoice not found"})

        from ..services.invoice_pdf import render_invoice_pdf

        pdf_bytes = render_invoice_pdf(inv)

        result = {
            "success": True,
            "invoice_number": inv["invoice_number"],
            "pdf_size_bytes": len(pdf_bytes),
        }

        if save_to_disk:
            from ..config import settings
            save_base = os.path.expanduser(settings.invoicing.auto_invoice_save_path)
            issue_date = inv.get("issue_date")
            if isinstance(issue_date, str):
                issue_date = date.fromisoformat(issue_date)
            year = issue_date.year if issue_date else date.today().year
            customer_name = inv.get("customer_name", "Customer")
            customer_folder = os.path.join(save_base, str(year), customer_name)
            os.makedirs(customer_folder, exist_ok=True)
            pdf_filename = f"{inv['invoice_number']}.pdf"
            pdf_path = os.path.join(customer_folder, pdf_filename)
            with open(pdf_path, "wb") as f:
                f.write(pdf_bytes)
            result["pdf_path"] = pdf_path

        return json.dumps(result, default=str)
    except Exception as exc:
        return _tool_failure_json(exc, "export_invoice_pdf", success=False)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if "--sse" in sys.argv:
        # Streamable HTTP transport (preferred by claude.ai connectors;
        # mcp.sse_app() is being deprecated). This write-capable surface
        # refuses to start without a non-placeholder bearer token.
        from ._shared_database import run_http_with_shared_database
        import uvicorn
        from mcp.server.transport_security import TransportSecuritySettings

        from ..config import settings

        mcp.settings.host = settings.mcp.host
        mcp.settings.port = settings.mcp.invoicing_port
        # Required when accessed via reverse proxy (Tailscale Funnel,
        # Cloudflare, etc.) -- Host header won't match 127.0.0.1.
        mcp.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
        )
        secured_app = _streamable_http_app()

        run_http_with_shared_database(
            uvicorn.Config(
                secured_app,
                host=settings.mcp.host,
                port=settings.mcp.invoicing_port,
                log_level="info",
            ),
            _prepare,
        )
    else:
        from ._shared_database import run_stdio_with_shared_database

        run_stdio_with_shared_database(mcp, _prepare)
