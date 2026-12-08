"""
Invoice repository for billing and payment tracking.

Provides CRUD operations for invoices and payments stored in PostgreSQL.
"""

import functools
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import getaddresses
from typing import Any, Optional, Sequence
from uuid import UUID, uuid4

from asyncpg.exceptions import UniqueViolationError

from ..database import get_db_pool
from ..exceptions import DatabaseUnavailableError, DatabaseOperationError
from .. import recurring_invoice_schema as _recurring_invoice_schema

# Keep the established invoice-module schema helper surface while the
# implementation itself stays dependency-light for read-only migration probes.
_RECURRING_INVOICE_DEDUP_INDEX = _recurring_invoice_schema._RECURRING_INVOICE_DEDUP_INDEX
_RECURRING_INVOICE_DEDUP_INDEX_KEYS = (
    _recurring_invoice_schema._RECURRING_INVOICE_DEDUP_INDEX_KEYS
)
_RECURRING_INVOICE_DEDUP_INDEX_PREDICATE_CLAUSES = (
    _recurring_invoice_schema._RECURRING_INVOICE_DEDUP_INDEX_PREDICATE_CLAUSES
)
_RECURRING_INVOICE_DEDUP_CONSTRAINTS = (
    _recurring_invoice_schema._RECURRING_INVOICE_DEDUP_CONSTRAINTS
)
_RECURRING_INVOICE_DEDUP_CONSTRAINT_EXPRESSIONS = (
    _recurring_invoice_schema._RECURRING_INVOICE_DEDUP_CONSTRAINT_EXPRESSIONS
)
_normalize_schema_definition = _recurring_invoice_schema._normalize_schema_definition
_canonicalize_catalog_expression = (
    _recurring_invoice_schema._canonicalize_catalog_expression
)
_canonicalize_catalog_constraint_expression = (
    _recurring_invoice_schema._canonicalize_catalog_constraint_expression
)
_recurring_index_predicate_ready = _recurring_invoice_schema._recurring_index_predicate_ready
recurring_invoice_dedup_schema_ready = (
    _recurring_invoice_schema.recurring_invoice_dedup_schema_ready
)

logger = logging.getLogger("atlas.storage.invoice")


# Only the commercial-billing approval writer sets this marker.  Its line
# amounts are derived from retained whole-minute evidence, so a later
# non-financial draft edit must preserve those exact cents rather than multiply
# a rounded display quantity by its unit price again.
_COMMERCIAL_BILLING_EXACT_LINE_AMOUNTS_MARKER = "commercialBillingExactLineAmounts"
@dataclass(frozen=True)
class InvoicePaymentRecordOutcome:
    """Internal singular-payment result with atomic replay classification."""

    payment: dict[str, Any]
    replayed: bool


def _line_items_are_billable(items: list[dict]) -> bool:
    """Return True when replacement line items show the hours were entered.

    This decides when ``update_invoice`` clears ``metadata.needs_hours``, the
    blocker the monthly generator sets on Per Hour drafts whose placeholder
    lines carry quantity 0. Hours count as entered when:

    * there is at least one line;
    * no line still has an effective quantity of 0 (a placeholder); and
    * at least one line bills work: effective quantity > 0 and unit price > 0.

    The other lines may be credits or no-charge lines (a negative quantity, or
    a negative or zero unit price). Effective values use the defaults billing
    uses in ``_line_items_with_amounts``: quantity 1, unit price 0. A quantity
    or unit price that is not a finite number keeps the blocker.
    """
    if not items:
        return False
    bills_work = False
    for item in items:
        try:
            quantity = Decimal(str(item.get("quantity", 1)))
            unit_price = Decimal(str(item.get("unit_price", 0)))
        except (InvalidOperation, AttributeError):
            return False
        if not (quantity.is_finite() and unit_price.is_finite()):
            return False
        if quantity == 0:
            return False
        if quantity > 0 and unit_price > 0:
            bills_work = True
    return bills_work


def _line_items_with_amounts(items: list[dict], *, overwrite: bool) -> list[dict]:
    """Return line items with calculated amounts, optionally replacing stale values."""
    normalized: list[dict] = []
    for item in items:
        line = dict(item)
        if overwrite or "amount" not in line:
            line["amount"] = float(
                Decimal(str(line.get("quantity", 1))) * Decimal(str(line.get("unit_price", 0)))
            )
        normalized.append(line)
    return normalized


def _line_items_subtotal(
    items: list[dict], *, prefer_recorded_amounts: bool
) -> Decimal:
    """Calculate a draft subtotal without losing trusted committed cents.

    A notes-only or due-date-only edit does not replace the line-item evidence.
    A commercial-billing approval explicitly marks its persisted amounts as
    authoritative because an hourly line can display rounded hours while its
    approved amount was calculated from whole minutes.  Generic invoices do
    not receive that authority: their caller-supplied ``amount`` field remains
    display data and their subtotal is recalculated from quantity and price.
    Replacing line items always retains the existing recalculation behavior.
    """

    subtotal = Decimal("0")
    for item in items:
        amount: Decimal | None = None
        if prefer_recorded_amounts and "amount" in item:
            try:
                recorded = Decimal(str(item["amount"]))
            except (InvalidOperation, TypeError, ValueError):
                recorded = None
            if (
                recorded is not None
                and recorded.is_finite()
                and recorded == recorded.quantize(Decimal("0.01"))
            ):
                amount = recorded
        if amount is None:
            amount = Decimal(str(item.get("quantity", 1))) * Decimal(
                str(item.get("unit_price", 0))
            )
        subtotal += amount
    return subtotal


def _has_trusted_commercial_billing_line_amounts(invoice: dict[str, Any]) -> bool:
    """Return whether approved commercial evidence may retain line amounts.

    The generic repository and MCP create paths accept line-item dictionaries
    from callers, including an optional ``amount`` field.  Those fields cannot
    become authoritative merely because a later edit omitted ``line_items``.
    The approval writer is the one controlled producer that records exact-cent
    amounts from retained billing evidence and marks that fact explicitly.
    """

    metadata = invoice.get("metadata")
    return (
        invoice.get("source") == "eom_commercial_billing"
        and isinstance(metadata, dict)
        and metadata.get(_COMMERCIAL_BILLING_EXACT_LINE_AMOUNTS_MARKER) is True
    )


@dataclass(frozen=True)
class _PricedLines:
    items: list[dict]
    tax_rate: float
    discount: float
    subtotal: Decimal
    tax_amount: Decimal
    total: Decimal
    metadata: dict


def _price_lines(
    current: dict,
    line_items: Optional[list[dict]],
    *,
    tax_rate: Optional[float] = None,
    discount_amount: Optional[float] = None,
) -> _PricedLines:
    """Price an invoice's lines the one way invoice edits do.

    Replacement lines get freshly calculated amounts; ``needs_hours`` clears
    only when replacement lines pass ``_line_items_are_billable``.
    """
    items = _line_items_with_amounts(
        line_items if line_items is not None else current["line_items"],
        overwrite=line_items is not None,
    )
    tax_r = tax_rate if tax_rate is not None else float(current["tax_rate"])
    disc = (
        discount_amount
        if discount_amount is not None
        else float(current["discount_amount"])
    )
    metadata = current.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    if (
        line_items is not None
        and metadata.get("needs_hours")
        and _line_items_are_billable(items)
    ):
        metadata = {**metadata, "needs_hours": False}

    subtotal = _line_items_subtotal(
        items,
        prefer_recorded_amounts=(
            line_items is None
            and _has_trusted_commercial_billing_line_amounts(current)
        ),
    )
    tax_amt = subtotal * Decimal(str(tax_r))
    total = subtotal + tax_amt - Decimal(str(disc))
    return _PricedLines(items, tax_r, disc, subtotal, tax_amt, total, metadata)


_RECURRING_INVOICE_SOURCES = ("monthly_auto", "eom_commercial_billing")

# Columns migration 385 adds; the legacy-period guard applies only once both
# exist, exactly as update_status has always checked.
_LEGACY_PERIOD_GUARD_READY_SQL = """
    SELECT NOT EXISTS (
        SELECT 1
        FROM (
            VALUES
                ('billing_period'),
                ('billing_period_legacy_null')
        ) AS required(column_name)
        WHERE NOT EXISTS (
            SELECT 1
            FROM information_schema.columns AS actual
            WHERE actual.table_schema = current_schema()
              AND actual.table_name = 'invoices'
              AND actual.column_name = required.column_name
        )
    )
"""


def _is_quarantined_legacy_recurring(row: Any) -> bool:
    """A recurring invoice whose billing period migration 385 quarantined.

    Such a void row must never become live again: its period is unknown, so
    neither the recurring unique index nor a writer's pre-check can see it.
    """
    return (
        row["source"] in _RECURRING_INVOICE_SOURCES
        and row["billing_period"] is None
        and bool(row["billing_period_legacy_null"])
    )


# The one query that asks whether a contact+period is already claimed: by a
# live recurring invoice, or by a reservation that still guards a quarantined
# historical collision.
_CONTACT_PERIOD_CLAIM_SQL = """
    SELECT source, invoice_number FROM invoices
    WHERE contact_id = $1
      AND billing_period = $2
      AND source IN ('monthly_auto', 'eom_commercial_billing')
      AND status <> 'void'
    UNION ALL
    SELECT
        'quarantined_collision' AS source,
        'historical billing_period collision for this contact+period -- see invoices.metadata.billing_period_backfill_collision' AS invoice_number
    FROM invoices_billing_period_reservations
    WHERE contact_id = $1
      AND billing_period = $2
      AND EXISTS (
          SELECT 1
          FROM invoices AS quarantined
          WHERE quarantined.contact_id = invoices_billing_period_reservations.contact_id
            AND quarantined.billing_period IS NULL
            AND quarantined.billing_period_legacy_null
            AND quarantined.status <> 'void'
            AND quarantined.source IN ('monthly_auto', 'eom_commercial_billing')
            AND quarantined.metadata->>'billing_period_backfill_collision' = 'true'
            AND quarantined.metadata->>'billing_period_backfill_candidate_period' =
                invoices_billing_period_reservations.billing_period
      )
    LIMIT 1
"""


class InvoiceRestoreError(Exception):
    """A restore request was refused; nothing was written.

    ``code`` names the refusal: not_found, not_void, legacy_quarantine,
    evidence_mismatch, period_conflict, period_reserved or
    idempotency_conflict.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class InvoiceRestoreOutcome:
    invoice: dict[str, Any]
    entry: dict[str, Any]
    replayed: bool


def invoice_number_match_location(
    invoice_number: str, subject: str, attachment_filenames: Sequence[str]
) -> Optional[str]:
    """Where a Sent message names the invoice: "subject", "attachment" or None.

    The number must appear as a whole token, case-insensitively: the
    characters next to it may not be letters, digits or "-", so INV-2026-0001
    does not match INV-2026-00012 or XINV-2026-0001 but does match
    INV-2026-0001.pdf.
    """
    token = re.compile(
        r"(?<![A-Za-z0-9-])" + re.escape(invoice_number) + r"(?![A-Za-z0-9-])",
        re.IGNORECASE,
    )
    if token.search(subject or ""):
        return "subject"
    if any(token.search(name) for name in attachment_filenames if isinstance(name, str)):
        return "attachment"
    return None


def _recipient_matches_customer(to: str, cc: str, customer_email: Optional[str]) -> bool:
    customer = {
        address.casefold()
        for _, address in getaddresses([customer_email or ""])
        if address
    }
    recipients = {
        address.casefold() for _, address in getaddresses([to or "", cc or ""]) if address
    }
    return bool(customer & recipients)


def _restore_request_fingerprint(
    invoice_id: UUID,
    gmail_message_id: str,
    reason: str,
    line_items: Optional[list[dict]],
) -> str:
    canonical = json.dumps(
        {
            "invoice_id": str(invoice_id),
            "gmail_message_id": gmail_message_id,
            "reason": reason,
            "line_items": line_items,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _iso(value: Any) -> Optional[str]:
    return value.isoformat() if isinstance(value, (date, datetime)) else value


# -- Derived invoice facts (plans/PR-Invoicing-MCP-Small-Model-Contract.md) --

# V1: the stored invoice statuses. The list tools' status filter also accepts
# "open", which means the receivables service's OPEN_INVOICE_STATUSES.
INVOICE_STATUSES = ("draft", "sent", "partial", "overdue", "paid", "void")
INVOICE_STATUS_OPEN = "open"
INVOICE_STATUS_FILTERS = INVOICE_STATUSES + (INVOICE_STATUS_OPEN,)
# V5: the marker the test fixtures carry.
TEST_INVOICE_SOURCE = "test"

_READ_SNAPSHOT_SQL = "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
_DERIVED_FACT_COLUMNS = (
    "facts_state.payment_state, facts_owed.amount_owed,"
    " facts_age.days_past_due, facts_state.is_test"
)


def _open_statuses() -> tuple[str, ...]:
    # Imported at call time: the receivables service owns the open statuses,
    # and this module stays importable without it (migration probes).
    from ...services.receivables import OPEN_INVOICE_STATUSES

    return tuple(OPEN_INVOICE_STATUSES)


def _sql_literals(values: Sequence[str]) -> str:
    """Render fixed vocabulary (module constants, never input) as SQL literals."""
    return ", ".join("'" + value.replace("'", "''") + "'" for value in values)


@functools.lru_cache(maxsize=1)
def _derived_facts_sql() -> str:
    """Contract V2 to V5: the one owner of the derived invoice facts.

    Joined to ``invoices i``; ``$1`` is always ``as_of``, the server's current
    date (the clock the receivables recalculation uses to set ``overdue``).
    A stored status outside V1, or an open invoice whose ``amount_paid`` is
    negative, is ``unknown``: no V2 arm describes it, so it is never folded
    into a known state and is owed nothing here.
    """
    open_statuses = _sql_literals(_open_statuses())
    return f"""
    CROSS JOIN LATERAL (
        SELECT CASE
                   WHEN i.status IN ('draft', 'void') THEN 'not_owed'
                   WHEN i.status = 'paid' THEN 'paid'
                   WHEN i.status IN ({open_statuses}) THEN CASE
                       WHEN i.amount_due <= 0 THEN 'paid'
                       WHEN i.amount_paid > 0 THEN 'partial'
                       WHEN i.amount_paid = 0 THEN 'unpaid'
                       ELSE 'unknown'
                   END
                   ELSE 'unknown'
               END AS payment_state,
               COALESCE(i.source = {_sql_literals((TEST_INVOICE_SOURCE,))}, false) AS is_test
    ) facts_state
    CROSS JOIN LATERAL (
        SELECT CASE WHEN facts_state.payment_state IN ('unpaid', 'partial')
                    THEN i.amount_due ELSE 0 END AS amount_owed
    ) facts_owed
    CROSS JOIN LATERAL (
        SELECT CASE WHEN facts_owed.amount_owed > 0 AND i.due_date < $1::date
                    THEN $1::date - i.due_date ELSE 0 END AS days_past_due
    ) facts_age
    """


def _money(value: Any) -> Optional[float]:
    # NUMERIC(12,2) converted once for JSON; no arithmetic happens on floats.
    return float(value) if isinstance(value, Decimal) else value


@dataclass(frozen=True)
class InvoiceQuery:
    """Contract L3: the invoice list filters. Every one is applied in SQL."""

    status: Optional[str] = None
    contact_id: Optional[UUID] = None
    business_context_id: Optional[str] = None
    keyword: Optional[str] = None
    from_date: Optional[date] = None
    to_date: Optional[date] = None
    include_test: bool = False

    def __post_init__(self) -> None:
        if self.status is not None and self.status not in INVOICE_STATUS_FILTERS:
            raise ValueError(f"unknown invoice status filter: {self.status!r}")


@dataclass(frozen=True)
class InvoicePage:
    as_of: date
    rows: list[dict]
    total_matching: int
    has_more: bool
    # (created_at, id) of the last row, when another page follows.
    next_after: Optional[tuple[datetime, UUID]]


@dataclass(frozen=True)
class InvoiceRecord:
    as_of: date
    invoice: Optional[dict]


@dataclass(frozen=True)
class ReceivablesSummary:
    """Contract S1 to S4: what customers owe, as of one read-only snapshot."""

    as_of: date
    totals: dict
    aging: dict
    customers: list[dict]
    total_matching: int
    has_more: bool
    # (amount_owed, contact key, name key) of the last row, when a page follows.
    next_after: Optional[tuple[Decimal, str, str]]
    unknown_status_count: int


# Contract S3: an open receivable is an invoice the derived facts say is owed
# and that is not a test fixture. An unknown state is owed nothing (V2).
_OPEN_RECEIVABLES_CTE = """
    open_receivables AS (
        SELECT i.contact_id, i.customer_name, i.issue_date, i.invoice_number,
               i.due_date, facts_state.payment_state, facts_owed.amount_owed,
               facts_age.days_past_due,
               COALESCE(i.contact_id::text, '') AS contact_key,
               CASE WHEN i.contact_id IS NULL THEN i.customer_name ELSE '' END AS name_key
        FROM invoices i {facts}
        WHERE facts_owed.amount_owed > 0 AND NOT facts_state.is_test
    ),
    customers AS (
        SELECT contact_key, name_key,
               (array_agg(contact_id))[1] AS contact_id,
               (array_agg(customer_name ORDER BY issue_date DESC, invoice_number DESC))[1]
                   AS customer_name,
               array_agg(DISTINCT customer_name) AS billed_names,
               SUM(amount_owed) AS amount_owed,
               COALESCE(SUM(amount_owed) FILTER (WHERE days_past_due > 0), 0) AS amount_overdue,
               count(*) AS open_invoice_count,
               count(*) FILTER (WHERE payment_state = 'partial') AS partially_paid_invoice_count,
               MIN(due_date) AS oldest_due_date,
               MAX(days_past_due) AS max_days_past_due
        FROM open_receivables
        GROUP BY contact_key, name_key
    )
"""


def _summary_customer_row(row: Any) -> dict:
    """Contract S2: one customer that owes, JSON-ready."""
    name = row["customer_name"]
    return {
        "contact_id": str(row["contact_id"]) if row["contact_id"] is not None else None,
        "customer_name": name,
        "other_names": sorted(other for other in row["billed_names"] if other != name),
        "amount_owed": _money(row["amount_owed"]),
        "amount_overdue": _money(row["amount_overdue"]),
        "open_invoice_count": row["open_invoice_count"],
        "partially_paid_invoice_count": row["partially_paid_invoice_count"],
        "oldest_due_date": _iso(row["oldest_due_date"]),
        "max_days_past_due": row["max_days_past_due"],
    }


def _compact_row(row: Any) -> dict:
    """Contract L1: one list row, JSON-ready; no line items and no metadata."""
    return {
        "invoice_number": row["invoice_number"],
        "customer_name": row["customer_name"],
        "status": row["status"],
        "payment_state": row["payment_state"],
        "amount_owed": _money(row["amount_owed"]),
        "days_past_due": row["days_past_due"],
        "due_date": _iso(row["due_date"]),
        "issue_date": _iso(row["issue_date"]),
        "total_amount": _money(row["total_amount"]),
        "amount_paid": _money(row["amount_paid"]),
        "invoice_id": str(row["id"]),
        "contact_id": str(row["contact_id"]) if row["contact_id"] is not None else None,
        "reminder_count": row["reminder_count"],
        "line_item_count": row["line_item_count"],
        "is_test": row["is_test"],
    }


class InvoiceRepository:
    """Repository for invoice and payment storage and retrieval."""

    def __init__(
        self,
        *,
        pool: Any = None,
        receivables_service: Any = None,
    ) -> None:
        self._pool_override = pool
        self._receivables_service_override = receivables_service

    def _get_pool(self) -> Any:
        if self._pool_override is not None:
            return self._pool_override
        return get_db_pool()

    def _get_receivables_service(self) -> Any:
        if self._receivables_service_override is not None:
            return self._receivables_service_override
        from ...services.receivables import get_receivables_service

        return get_receivables_service()

    async def recurring_dedup_ready(self) -> bool:
        """Return whether recurring-source invoice writes are safely fenced."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("recurring invoice dedup readiness")
        return await recurring_invoice_dedup_schema_ready(pool)

    # -- Invoice CRUD ----------------------------------------------

    async def create(
        self,
        customer_name: str,
        due_date: date,
        line_items: list[dict],
        contact_id: Optional[UUID] = None,
        customer_email: Optional[str] = None,
        customer_phone: Optional[str] = None,
        customer_address: Optional[str] = None,
        tax_rate: float = 0.0,
        discount_amount: float = 0.0,
        invoice_for: Optional[str] = None,
        contact_name: Optional[str] = None,
        issue_date: Optional[date] = None,
        source: str = "manual",
        source_ref: Optional[str] = None,
        appointment_id: Optional[UUID] = None,
        business_context_id: Optional[str] = None,
        notes: Optional[str] = None,
        metadata: Optional[dict] = None,
        billing_period: Optional[date] = None,
    ) -> dict:
        """Create a new invoice with auto-generated invoice number.

        billing_period: the date whose YYYY-Mon is embedded in the invoice
        number. Defaults to issue_date if not given. Set this to the first
        day of the period when invoicing past work (e.g. April 1 for an
        April-billing invoice issued in early May).

        Also persisted verbatim (as YYYY-MM) to invoices.billing_period for
        cross-pipeline recurring-invoice dedup (migration 385). Leave unset
        for ad-hoc/non-recurring invoices (e.g. the MCP create_invoice tool)
        so they never participate in the recurring-source uniqueness
        constraint.
        """
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("create invoice")

        invoice_id = uuid4()
        now = datetime.now(timezone.utc)
        issue = issue_date or date.today()

        # Calculate amounts from line items
        subtotal = sum(
            Decimal(str(item.get("quantity", 1))) * Decimal(str(item.get("unit_price", 0)))
            for item in line_items
        )
        tax_amt = subtotal * Decimal(str(tax_rate))
        total = subtotal + tax_amt - Decimal(str(discount_amount))

        # Ensure each line item has an amount field
        for item in line_items:
            if "amount" not in item:
                item["amount"] = float(
                    Decimal(str(item.get("quantity", 1))) * Decimal(str(item.get("unit_price", 0)))
                )

        try:
            args = (
                invoice_id,
                contact_id,
                customer_name,
                customer_email,
                customer_phone,
                customer_address,
                json.dumps(line_items),
                float(subtotal),
                float(tax_rate),
                float(tax_amt),
                float(discount_amount),
                float(total),
                issue,
                due_date,
                source,
                source_ref,
                appointment_id,
                business_context_id,
                "INV",  # $19 - prefix
                notes,
                json.dumps(metadata or {}),
                invoice_for,
                contact_name,
                now,
            )
            if billing_period is None:
                row = await pool.fetchrow(
                    """
                    INSERT INTO invoices (
                        id, invoice_number,
                        contact_id, customer_name, customer_email, customer_phone, customer_address,
                        line_items, subtotal, tax_rate, tax_amount, discount_amount, total_amount,
                        issue_date, due_date, status, source, source_ref, appointment_id,
                        business_context_id, notes, metadata, invoice_for, contact_name,
                        created_at, updated_at
                    )
                    VALUES (
                        $1,
                        (SELECT $19 || '-' || to_char($13::date, 'YYYY-Mon') || '-' || lpad(nextval('invoice_number_seq')::text, 4, '0')),
                        $2, $3, $4, $5, $6,
                        $7::jsonb, $8, $9, $10, $11, $12,
                        $13, $14, 'draft', $15, $16, $17,
                        $18, $20, $21::jsonb, $22, $23,
                        $24, $24
                    )
                    RETURNING *
                    """,
                    *args,
                )
            else:
                row = await pool.fetchrow(
                    """
                    INSERT INTO invoices (
                        id, invoice_number,
                        contact_id, customer_name, customer_email, customer_phone, customer_address,
                        line_items, subtotal, tax_rate, tax_amount, discount_amount, total_amount,
                        issue_date, due_date, status, source, source_ref, appointment_id,
                        business_context_id, notes, metadata, invoice_for, contact_name,
                        created_at, updated_at, billing_period
                    )
                    VALUES (
                        $1,
                        (SELECT $19 || '-' || to_char($25::date, 'YYYY-Mon') || '-' || lpad(nextval('invoice_number_seq')::text, 4, '0')),
                        $2, $3, $4, $5, $6,
                        $7::jsonb, $8, $9, $10, $11, $12,
                        $13, $14, 'draft', $15, $16, $17,
                        $18, $20, $21::jsonb, $22, $23,
                        $24, $24, to_char($25::date, 'YYYY-MM')
                    )
                    RETURNING *
                    """,
                    *args,
                    billing_period,
                )
            if row:
                logger.info("Created invoice %s number=%s total=%.2f", invoice_id, row["invoice_number"], total)
                return self._row_to_dict(row)
            raise DatabaseOperationError("create invoice", Exception("No row returned"))
        except (DatabaseUnavailableError, DatabaseOperationError):
            raise
        except Exception as e:
            logger.error("Failed to create invoice: %s", e)
            raise DatabaseOperationError("create invoice", e)

    async def get_by_id(self, invoice_id: UUID) -> Optional[dict]:
        """Get an invoice by ID."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get invoice by id")

        try:
            row = await pool.fetchrow("SELECT * FROM invoices WHERE id = $1", invoice_id)
            return self._row_to_dict(row) if row else None
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get invoice by id", e)

    async def get_by_source_ref(self, source_ref: str) -> Optional[dict]:
        """Get an invoice by source_ref (for deduplication)."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get invoice by source_ref")

        try:
            row = await pool.fetchrow(
                "SELECT * FROM invoices WHERE source_ref = $1", source_ref
            )
            return self._row_to_dict(row) if row else None
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get invoice by source_ref", e)

    async def get_by_contact_and_period(
        self, contact_id: UUID, billing_period: str
    ) -> Optional[dict]:
        """Return an existing non-void recurring invoice for one contact/period,
        or a synthetic hit if that contact/period still has a non-void
        quarantined invoice from an ambiguous historical collision (see
        migration 385's Backfill 2/2) rather than a backfilled period.

        Scoped to the two recurring auto-invoice sources (monthly_auto,
        eom_commercial_billing) so ad-hoc mcp_tool invoices and voided
        invoices never block a new recurring invoice. Used by both recurring
        writers as an app-level pre-check ahead of
        idx_invoices_recurring_contact_period_source (migration 385), which
        is the authoritative DB-enforced guarantee for every UNAMBIGUOUS
        period. A quarantined period has no row claiming
        idx_invoices_recurring_contact_period_source's slot (nothing does,
        by design -- see invoices_billing_period_reservations' migration
        comment), so this pre-check is that period's only guard; callers only
        read the returned dict's "source"/"invoice_number" keys, which the
        reservation branch synthesizes with a clearly-labeled placeholder.
        When every matching quarantined invoice is voided, the reservation
        stops blocking reissuance so it follows the same non-void invariant as
        the partial unique index.
        """
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get invoice by contact and period")

        try:
            row = await pool.fetchrow(
                _CONTACT_PERIOD_CLAIM_SQL, contact_id, billing_period
            )
            return self._row_to_dict(row) if row else None
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get invoice by contact and period", e)

    async def get_by_number(self, invoice_number: str) -> Optional[dict]:
        """Get an invoice by invoice number (e.g. INV-2026-0001)."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get invoice by number")

        try:
            row = await pool.fetchrow(
                "SELECT * FROM invoices WHERE lower(invoice_number) = lower($1)",
                invoice_number.strip(),
            )
            return self._row_to_dict(row) if row else None
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get invoice by number", e)

    async def get_by_contact_id(self, contact_id: UUID, limit: int = 20) -> list[dict]:
        """Get invoices for a CRM contact."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get invoices by contact")

        try:
            rows = await pool.fetch(
                """
                SELECT * FROM invoices
                WHERE contact_id = $1
                ORDER BY created_at DESC
                LIMIT $2
                """,
                contact_id,
                limit,
            )
            return [self._row_to_dict(row) for row in rows]
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get invoices by contact", e)

    async def update_status(
        self,
        invoice_id: UUID,
        status: str,
        sent_at: Optional[datetime] = None,
        sent_via: Optional[str] = None,
        paid_at: Optional[datetime] = None,
        voided_at: Optional[datetime] = None,
        void_reason: Optional[str] = None,
    ) -> None:
        """Update invoice status and related timestamps."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("update invoice status")

        try:
            legacy_period_guard_ready = bool(
                await pool.fetchval(_LEGACY_PERIOD_GUARD_READY_SQL)
            )

            mutation_guard = ""
            if legacy_period_guard_ready:
                mutation_guard = """
                AND NOT (
                    status = 'void'
                    AND $2 <> 'void'
                    AND source IN ('monthly_auto', 'eom_commercial_billing')
                    AND billing_period IS NULL
                    AND billing_period_legacy_null
                )
                """

            result = await pool.execute(
                f"""
                UPDATE invoices
                SET status = $2,
                    sent_at = COALESCE($3, sent_at),
                    sent_via = COALESCE($4, sent_via),
                    paid_at = COALESCE($5, paid_at),
                    voided_at = COALESCE($6, voided_at),
                    void_reason = COALESCE($7, void_reason),
                    updated_at = $8
                WHERE id = $1
                {mutation_guard}
                """,
                invoice_id,
                status,
                sent_at,
                sent_via,
                paid_at,
                voided_at,
                void_reason,
                datetime.now(timezone.utc),
            )
            if result == "UPDATE 0" and legacy_period_guard_ready:
                row = await pool.fetchrow(
                    """
                    SELECT status, source, billing_period, billing_period_legacy_null
                    FROM invoices
                    WHERE id = $1
                    """,
                    invoice_id,
                )
                if (
                    row
                    and row["status"] == "void"
                    and status != "void"
                    and _is_quarantined_legacy_recurring(row)
                ):
                    raise DatabaseOperationError(
                        "update invoice status",
                        Exception(
                            "Cannot reactivate a voided legacy recurring invoice "
                            "whose billing period was quarantined during backfill"
                        ),
                    )
        except DatabaseUnavailableError:
            raise
        except DatabaseOperationError:
            raise
        except Exception as e:
            raise DatabaseOperationError("update invoice status", e)

    async def restore_voided_invoice(
        self,
        invoice_id: UUID,
        *,
        evidence: dict[str, Any],
        reason: str,
        idempotency_key: str,
        line_items: Optional[list[dict]] = None,
    ) -> InvoiceRestoreOutcome:
        """Return a wrongly voided invoice to its post-send state.

        Contract: plans/PR-Invoicing-Restore-Voided-Invoice.md. ``evidence`` is
        what ``GmailTransport.get_sent_message_evidence`` returned for the
        Sent message that delivered the invoice. One transaction locks the
        invoice row, re-checks it, writes the restore and its audit entry, and
        applies the receivables balance and status rule; every refusal raises
        ``InvoiceRestoreError`` before anything is written.
        """
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("restore voided invoice")

        fingerprint = _restore_request_fingerprint(
            invoice_id, evidence["gmail_message_id"], reason, line_items
        )
        try:
            async with pool.transaction() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM invoices WHERE id = $1 FOR UPDATE", invoice_id
                )
                if not row:
                    raise InvoiceRestoreError("not_found", "Invoice not found")
                current = self._row_to_dict(row)
                metadata = current["metadata"] if isinstance(current["metadata"], dict) else {}
                restorations = metadata.get("restorations")
                restorations = list(restorations) if isinstance(restorations, list) else []

                keyed = [
                    entry
                    for entry in restorations
                    if isinstance(entry, dict)
                    and entry.get("idempotency_key") == idempotency_key
                ]
                if keyed:
                    latest = restorations[-1]
                    if (
                        keyed[-1] is latest
                        and latest.get("request_fingerprint") == fingerprint
                        and current["status"] != "void"
                    ):
                        return InvoiceRestoreOutcome(current, latest, replayed=True)
                    raise InvoiceRestoreError(
                        "idempotency_conflict",
                        "idempotency_key was already used for a different restore of this invoice",
                    )

                if current["status"] != "void":
                    raise InvoiceRestoreError(
                        "not_void", f"Invoice is {current['status']}, not void"
                    )
                guard_ready = bool(await conn.fetchval(_LEGACY_PERIOD_GUARD_READY_SQL))
                if guard_ready and _is_quarantined_legacy_recurring(current):
                    raise InvoiceRestoreError(
                        "legacy_quarantine",
                        "Cannot reactivate a voided legacy recurring invoice whose "
                        "billing period was quarantined during backfill",
                    )

                matched_in = invoice_number_match_location(
                    current["invoice_number"],
                    evidence.get("subject") or "",
                    evidence.get("attachment_filenames") or [],
                )
                if matched_in is None:
                    raise InvoiceRestoreError(
                        "evidence_mismatch",
                        "The Sent message does not name this invoice number in its "
                        "subject or attachment file names",
                    )

                if (
                    guard_ready
                    and current.get("contact_id") is not None
                    and current.get("billing_period") is not None
                    and current.get("source") in _RECURRING_INVOICE_SOURCES
                ):
                    claim = await conn.fetchrow(
                        _CONTACT_PERIOD_CLAIM_SQL,
                        current["contact_id"],
                        current["billing_period"],
                    )
                    if claim and claim["source"] == "quarantined_collision":
                        raise InvoiceRestoreError(
                            "period_reserved",
                            "This customer and billing period are reserved by a "
                            "quarantined historical invoice",
                        )
                    if claim:
                        raise InvoiceRestoreError(
                            "period_conflict",
                            f"{claim['invoice_number']} already bills this customer "
                            "for the same period",
                        )

                priced = _price_lines(current, line_items) if line_items is not None else None
                if priced is not None:
                    metadata = priced.metadata
                now = datetime.now(timezone.utc)
                entry: dict[str, Any] = {
                    "restored_at": now.isoformat(),
                    "reason": reason,
                    "idempotency_key": idempotency_key,
                    "request_fingerprint": fingerprint,
                    "evidence": {
                        "gmail_message_id": evidence["gmail_message_id"],
                        "thread_id": evidence.get("thread_id"),
                        "rfc_message_id": evidence.get("rfc_message_id"),
                        "sent_at": _iso(evidence["sent_at"]),
                        "subject": evidence.get("subject") or "",
                        "to": evidence.get("to") or "",
                        "cc": evidence.get("cc") or "",
                        "matched_in": matched_in,
                        "recipient_matches_customer": _recipient_matches_customer(
                            evidence.get("to") or "",
                            evidence.get("cc") or "",
                            current.get("customer_email"),
                        ),
                    },
                    "previous": {
                        "status": current["status"],
                        "voided_at": _iso(current.get("voided_at")),
                        "void_reason": current.get("void_reason"),
                        "sent_at": _iso(current.get("sent_at")),
                        "sent_via": current.get("sent_via"),
                    },
                }
                if priced is not None:
                    entry.update(
                        {
                            "old_line_items": current["line_items"],
                            "old_total": current["total_amount"],
                            "new_line_items": priced.items,
                            "new_total": float(priced.total),
                        }
                    )
                metadata = {**metadata, "restorations": [*restorations, entry]}

                # The row is locked and every guard above read it under that
                # lock, so status = 'void' here only restates the checked state.
                try:
                    result = await conn.execute(
                        """
                        UPDATE invoices
                        SET status = 'sent',
                            sent_at = $2,
                            sent_via = 'gmail',
                            voided_at = NULL,
                            void_reason = NULL,
                            metadata = $3::jsonb,
                            line_items = COALESCE($4::jsonb, line_items),
                            subtotal = COALESCE($5, subtotal),
                            tax_amount = COALESCE($6, tax_amount),
                            total_amount = COALESCE($7, total_amount),
                            updated_at = $8
                        WHERE id = $1
                          AND status = 'void'
                        """,
                        invoice_id,
                        evidence["sent_at"],
                        json.dumps(metadata, default=str),
                        json.dumps(priced.items) if priced is not None else None,
                        float(priced.subtotal) if priced is not None else None,
                        float(priced.tax_amount) if priced is not None else None,
                        float(priced.total) if priced is not None else None,
                        now,
                    )
                except UniqueViolationError as exc:
                    if exc.constraint_name == _RECURRING_INVOICE_DEDUP_INDEX:
                        raise InvoiceRestoreError(
                            "period_conflict",
                            "Another live recurring invoice already bills this "
                            "customer for the same period",
                        ) from exc
                    raise
                if result != "UPDATE 1":
                    raise DatabaseOperationError(
                        "restore voided invoice",
                        Exception(f"restore wrote {result!r} under the row lock"),
                    )
                await self._get_receivables_service().recalculate_invoices_in_transaction(
                    conn, [invoice_id]
                )
                restored = await conn.fetchrow(
                    "SELECT * FROM invoices WHERE id = $1", invoice_id
                )
                return InvoiceRestoreOutcome(
                    self._row_to_dict(restored), entry, replayed=False
                )
        except (InvoiceRestoreError, DatabaseUnavailableError, DatabaseOperationError):
            raise
        except Exception as e:
            raise DatabaseOperationError("restore voided invoice", e)

    async def update_invoice(
        self,
        invoice_id: UUID,
        line_items: Optional[list[dict]] = None,
        due_date: Optional[date] = None,
        notes: Optional[str] = None,
        tax_rate: Optional[float] = None,
        discount_amount: Optional[float] = None,
        invoice_for: Optional[str] = None,
        contact_name: Optional[str] = None,
    ) -> Optional[dict]:
        """Update a draft invoice. Only draft invoices can be edited."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("update invoice")

        # Verify draft status
        current = await self.get_by_id(invoice_id)
        if not current:
            return None
        if current["status"] != "draft":
            raise DatabaseOperationError(
                "update invoice",
                Exception(f"Cannot edit invoice with status '{current['status']}' (must be 'draft')"),
            )

        # Recalculate amounts if line_items or rates change
        priced = _price_lines(
            current,
            line_items,
            tax_rate=tax_rate,
            discount_amount=discount_amount,
        )
        items = priced.items
        tax_r = priced.tax_rate
        disc = priced.discount
        metadata = priced.metadata
        subtotal = priced.subtotal
        tax_amt = priced.tax_amount
        total = priced.total

        try:
            row = await pool.fetchrow(
                """
                UPDATE invoices
                SET line_items = $2::jsonb,
                    due_date = COALESCE($3, due_date),
                    notes = COALESCE($4, notes),
                    tax_rate = $5,
                    tax_amount = $6,
                    discount_amount = $7,
                    subtotal = $8,
                    total_amount = $9,
                    invoice_for = COALESCE($10, invoice_for),
                    contact_name = COALESCE($11, contact_name),
                    metadata = $12::jsonb,
                    updated_at = $13
                WHERE id = $1
                RETURNING *
                """,
                invoice_id,
                json.dumps(items),
                due_date,
                notes,
                float(tax_r),
                float(tax_amt),
                float(disc),
                float(subtotal),
                float(total),
                invoice_for,
                contact_name,
                json.dumps(metadata),
                datetime.now(timezone.utc),
            )
            return self._row_to_dict(row) if row else None
        except (DatabaseUnavailableError, DatabaseOperationError):
            raise
        except Exception as e:
            raise DatabaseOperationError("update invoice", e)

    async def get_outstanding(
        self,
        business_context_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict]:
        """Get outstanding invoices (sent, partial, overdue)."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get outstanding invoices")

        try:
            if business_context_id:
                rows = await pool.fetch(
                    """
                    SELECT * FROM invoices
                    WHERE status IN ('sent', 'partial', 'overdue')
                      AND business_context_id = $1
                    ORDER BY due_date ASC
                    LIMIT $2
                    """,
                    business_context_id,
                    limit,
                )
            else:
                rows = await pool.fetch(
                    """
                    SELECT * FROM invoices
                    WHERE status IN ('sent', 'partial', 'overdue')
                    ORDER BY due_date ASC
                    LIMIT $1
                    """,
                    limit,
                )
            return [self._row_to_dict(row) for row in rows]
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get outstanding invoices", e)

    async def get_overdue(self, as_of_date: Optional[date] = None) -> list[dict]:
        """Get invoices past due date that are still unpaid."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get overdue invoices")

        check_date = as_of_date or date.today()
        try:
            rows = await pool.fetch(
                """
                SELECT * FROM invoices
                WHERE due_date < $1
                  AND status IN ('sent', 'partial', 'overdue')
                  AND amount_due > 0
                ORDER BY due_date ASC
                LIMIT 500
                """,
                check_date,
            )
            return [self._row_to_dict(row) for row in rows]
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get overdue invoices", e)

    async def mark_overdue(self, invoice_id: UUID) -> None:
        """Mark an invoice as overdue."""
        await self.update_status(invoice_id, "overdue")

    async def update_reminder(self, invoice_id: UUID) -> None:
        """Increment reminder count and update last_reminder_at."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("update invoice reminder")

        try:
            await pool.execute(
                """
                UPDATE invoices
                SET reminder_count = reminder_count + 1,
                    last_reminder_at = $2,
                    updated_at = $2
                WHERE id = $1
                """,
                invoice_id,
                datetime.now(timezone.utc),
            )
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("update invoice reminder", e)

    async def search(
        self,
        keyword: Optional[str] = None,
        contact_id: Optional[UUID] = None,
        status: Optional[str] = None,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None,
        limit: int = 50,
    ) -> list[dict]:
        """Search invoices with multiple filters."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("search invoices")

        conditions = []
        params: list = []
        idx = 1

        if keyword:
            conditions.append(
                f"(invoice_number ILIKE ${idx} OR customer_name ILIKE ${idx} OR notes ILIKE ${idx})"
            )
            params.append(f"%{keyword}%")
            idx += 1
        if contact_id:
            conditions.append(f"contact_id = ${idx}")
            params.append(contact_id)
            idx += 1
        if status:
            conditions.append(f"status = ${idx}")
            params.append(status)
            idx += 1
        if from_date:
            conditions.append(f"issue_date >= ${idx}")
            params.append(from_date)
            idx += 1
        if to_date:
            conditions.append(f"issue_date <= ${idx}")
            params.append(to_date)
            idx += 1

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)

        try:
            rows = await pool.fetch(
                f"""
                SELECT * FROM invoices
                {where}
                ORDER BY created_at DESC
                LIMIT ${idx}
                """,
                *params,
            )
            return [self._row_to_dict(row) for row in rows]
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("search invoices", e)

    # -- Read model (plans/PR-Invoicing-MCP-Small-Model-Contract.md) -------

    def _query_conditions(self, query: "InvoiceQuery", params: list) -> list[str]:
        """Contract L3: every list filter as SQL, applied before any limit."""

        def bind(value: Any) -> str:
            params.append(value)
            return f"${len(params)}"

        conditions: list[str] = []
        if query.status == INVOICE_STATUS_OPEN:
            conditions.append(f"i.status = ANY({bind(list(_open_statuses()))}::text[])")
        elif query.status is not None:
            conditions.append(f"i.status = {bind(query.status)}")
        if query.contact_id is not None:
            conditions.append(f"i.contact_id = {bind(query.contact_id)}")
        if query.business_context_id:
            conditions.append(f"i.business_context_id = {bind(query.business_context_id)}")
        if query.keyword:
            pattern = bind(f"%{query.keyword}%")
            conditions.append(
                f"(i.invoice_number ILIKE {pattern} OR i.customer_name ILIKE {pattern}"
                f" OR i.notes ILIKE {pattern})"
            )
        if query.from_date is not None:
            conditions.append(f"i.issue_date >= {bind(query.from_date)}")
        if query.to_date is not None:
            conditions.append(f"i.issue_date <= {bind(query.to_date)}")
        if not query.include_test:
            conditions.append("NOT facts_state.is_test")
        return conditions

    async def list_invoice_page(
        self,
        query: "InvoiceQuery",
        *,
        limit: int,
        after: Optional[tuple[datetime, UUID]] = None,
        as_of: Optional[date] = None,
    ) -> "InvoicePage":
        """Contract L2/L3: one page of compact invoice rows, newest first.

        ``total_matching`` and the page are read in one REPEATABLE READ, READ
        ONLY transaction, so a response never disagrees with itself. ``after``
        is the ``(created_at, id)`` of the last row of the previous page.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        as_of = as_of or date.today()
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("list invoices")

        params: list = [as_of]
        conditions = self._query_conditions(query, params)
        count_where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        page_params = list(params)
        page_conditions = list(conditions)
        if after is not None:
            page_params.extend(after)
            page_conditions.append(
                f"(i.created_at, i.id) < (${len(page_params) - 1}::timestamptz,"
                f" ${len(page_params)}::uuid)"
            )
        page_params.append(limit + 1)
        page_where = f"WHERE {' AND '.join(page_conditions)}" if page_conditions else ""
        facts = _derived_facts_sql()

        try:
            async with pool.transaction() as conn:
                await conn.execute(_READ_SNAPSHOT_SQL)
                total = await conn.fetchval(
                    f"SELECT count(*) FROM invoices i {facts} {count_where}", *params
                )
                rows = await conn.fetch(
                    f"""
                    SELECT i.id, i.created_at, i.invoice_number, i.customer_name,
                           i.status, {_DERIVED_FACT_COLUMNS}, i.due_date,
                           i.issue_date, i.total_amount, i.amount_paid,
                           i.contact_id, i.reminder_count,
                           CASE WHEN jsonb_typeof(i.line_items) = 'array'
                                THEN jsonb_array_length(i.line_items) ELSE 0
                           END AS line_item_count
                    FROM invoices i {facts}
                    {page_where}
                    ORDER BY i.created_at DESC, i.id DESC
                    LIMIT ${len(page_params)}
                    """,
                    *page_params,
                )
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("list invoices", e)

        has_more = len(rows) > limit
        rows = rows[:limit]
        return InvoicePage(
            as_of=as_of,
            rows=[_compact_row(row) for row in rows],
            total_matching=int(total),
            has_more=has_more,
            next_after=(rows[-1]["created_at"], rows[-1]["id"]) if has_more else None,
        )

    async def list_draft_invoices(
        self,
        *,
        contact_id: Optional[UUID] = None,
        business_context_id: Optional[str] = None,
        as_of: Optional[date] = None,
    ) -> list[dict]:
        """Every draft matching the filters, newest first, test drafts included.

        The draft review tool must show everything ``approve_and_send`` could
        mail, so nothing here hides test rows; each row carries ``is_test``.
        One statement, so the rows are one snapshot.
        """
        as_of = as_of or date.today()
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("list draft invoices")

        params: list = [as_of]
        conditions = self._query_conditions(
            InvoiceQuery(
                status="draft",
                contact_id=contact_id,
                business_context_id=business_context_id,
                include_test=True,
            ),
            params,
        )
        try:
            rows = await pool.fetch(
                f"""
                SELECT i.id, i.invoice_number, i.customer_name, i.customer_email,
                       i.contact_id, i.total_amount, i.issue_date, i.due_date,
                       i.metadata, facts_state.is_test
                FROM invoices i {_derived_facts_sql()}
                WHERE {' AND '.join(conditions)}
                ORDER BY i.created_at DESC, i.id DESC
                """,
                *params,
            )
            return [self._row_to_dict(row) for row in rows]
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("list draft invoices", e)

    async def receivables_summary(
        self,
        *,
        limit: int,
        after: Optional[tuple[Decimal, str, str]] = None,
        as_of: Optional[date] = None,
    ) -> "ReceivablesSummary":
        """Contract S1 to S5: totals, aging and one page of customers that owe.

        Everything is read in one REPEATABLE READ, READ ONLY transaction and
        summed in SQL NUMERIC over every open receivable, never over the page.
        Customers sort by amount owed (largest first), then contact, then name;
        ``after`` is that key for the last row of the previous page.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        as_of = as_of or date.today()
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("receivables summary")

        facts = _derived_facts_sql()
        cte = _OPEN_RECEIVABLES_CTE.format(facts=facts)
        page_params: list = [as_of]
        keyset = ""
        if after is not None:
            page_params.extend(after)
            keyset = (
                'WHERE amount_owed < $2::numeric OR (amount_owed = $2::numeric'
                ' AND (contact_key COLLATE "C", name_key COLLATE "C") > ($3, $4))'
            )
        page_params.append(limit + 1)
        try:
            async with pool.transaction() as conn:
                await conn.execute(_READ_SNAPSHOT_SQL)
                totals = await conn.fetchrow(
                    f"""
                    WITH {cte}
                    SELECT COALESCE(SUM(amount_owed), 0) AS total_owed,
                           COALESCE(SUM(amount_owed) FILTER (WHERE days_past_due > 0), 0)
                               AS total_overdue,
                           COALESCE(SUM(amount_owed) FILTER (WHERE days_past_due = 0), 0)
                               AS total_current,
                           count(*) AS open_invoice_count,
                           (SELECT count(*) FROM customers) AS customer_count,
                           COALESCE(SUM(amount_owed) FILTER (
                               WHERE days_past_due BETWEEN 1 AND 30), 0) AS days_1_30,
                           COALESCE(SUM(amount_owed) FILTER (
                               WHERE days_past_due BETWEEN 31 AND 60), 0) AS days_31_60,
                           COALESCE(SUM(amount_owed) FILTER (
                               WHERE days_past_due BETWEEN 61 AND 90), 0) AS days_61_90,
                           COALESCE(SUM(amount_owed) FILTER (
                               WHERE days_past_due > 90), 0) AS days_over_90
                    FROM open_receivables
                    """,
                    as_of,
                )
                unknown = await conn.fetchval(
                    f"""
                    SELECT count(*) FROM invoices i {facts}
                    WHERE facts_state.payment_state = 'unknown' AND NOT facts_state.is_test
                    """,
                    as_of,
                )
                rows = await conn.fetch(
                    f"""
                    WITH {cte}
                    SELECT * FROM customers
                    {keyset}
                    ORDER BY amount_owed DESC, contact_key COLLATE "C", name_key COLLATE "C"
                    LIMIT ${len(page_params)}
                    """,
                    *page_params,
                )
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("receivables summary", e)

        has_more = len(rows) > limit
        rows = rows[:limit]
        next_after = None
        if has_more:
            last = rows[-1]
            next_after = (last["amount_owed"], last["contact_key"], last["name_key"])
        return ReceivablesSummary(
            as_of=as_of,
            totals={
                "total_owed": _money(totals["total_owed"]),
                "total_overdue": _money(totals["total_overdue"]),
                "total_current": _money(totals["total_current"]),
                "open_invoice_count": totals["open_invoice_count"],
                "customer_count": totals["customer_count"],
            },
            aging={
                "current": _money(totals["total_current"]),
                "days_1_30": _money(totals["days_1_30"]),
                "days_31_60": _money(totals["days_31_60"]),
                "days_61_90": _money(totals["days_61_90"]),
                "days_over_90": _money(totals["days_over_90"]),
            },
            customers=[_summary_customer_row(row) for row in rows],
            total_matching=int(totals["customer_count"]),
            has_more=has_more,
            next_after=next_after,
            unknown_status_count=int(unknown),
        )

    async def get_invoice_record(
        self,
        *,
        invoice_id: Optional[UUID] = None,
        invoice_number: Optional[str] = None,
        as_of: Optional[date] = None,
    ) -> InvoiceRecord:
        """One full invoice row plus the derived facts (contract V2 to V5)."""
        if (invoice_id is None) == (invoice_number is None):
            raise ValueError("pass exactly one of invoice_id or invoice_number")
        as_of = as_of or date.today()
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get invoice record")

        if invoice_id is not None:
            where, key = "i.id = $2", invoice_id
        else:
            where, key = "lower(i.invoice_number) = lower($2)", invoice_number.strip()
        try:
            row = await pool.fetchrow(
                f"""
                SELECT i.*, {_DERIVED_FACT_COLUMNS}
                FROM invoices i {_derived_facts_sql()}
                WHERE {where}
                """,
                as_of,
                key,
            )
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get invoice record", e)
        return InvoiceRecord(as_of=as_of, invoice=self._row_to_dict(row) if row else None)

    # -- Payments --------------------------------------------------

    async def record_payment(
        self,
        invoice_id: UUID,
        amount: float,
        payment_method: str = "other",
        payment_date: Optional[date] = None,
        reference: Optional[str] = None,
        notes: Optional[str] = None,
        recorded_by: Optional[str] = None,
        metadata: Optional[dict] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict:
        """Compatibility wrapper for a one-invoice receipt."""
        outcome = await self.record_payment_with_outcome(
            invoice_id=invoice_id,
            amount=amount,
            payment_method=payment_method,
            payment_date=payment_date,
            reference=reference,
            notes=notes,
            recorded_by=recorded_by,
            metadata=metadata,
            idempotency_key=idempotency_key,
        )
        return outcome.payment

    async def record_payment_with_outcome(
        self,
        invoice_id: UUID,
        amount: float,
        payment_method: str = "other",
        payment_date: Optional[date] = None,
        reference: Optional[str] = None,
        notes: Optional[str] = None,
        recorded_by: Optional[str] = None,
        metadata: Optional[dict] = None,
        idempotency_key: Optional[str] = None,
    ) -> InvoicePaymentRecordOutcome:
        """Record one invoice payment and retain first-write/replay state internally."""
        invoice = await self.get_by_id(invoice_id)
        if not invoice:
            raise DatabaseOperationError(
                "record payment", Exception(f"Invoice not found: {invoice_id}")
            )
        try:
            # The long-lived singular MCP tool historically accepted calls without
            # an idempotency key. Preserve that surface and its append semantics:
            # two identical-looking receipts may be two real payments. Callers that
            # need retry deduplication must supply and reuse an operation key.
            compatibility_key = idempotency_key or f"invoice-repository-{uuid4()}"

            receipt_outcome = (
                await self._get_receivables_service().create_payment_with_outcome(
                    contact_id=invoice.get("contact_id"),
                    payer_name=invoice["customer_name"],
                    total_amount=Decimal(str(amount)),
                    payment_method=payment_method,
                    received_date=payment_date or date.today(),
                    allocations=[{"invoice_id": invoice_id, "amount": amount}],
                    reference=reference,
                    notes=notes,
                    recorded_by=recorded_by,
                    metadata=metadata,
                    source="invoice_repository",
                    idempotency_key=compatibility_key,
                    enforce_api_methods=False,
                )
            )
            receipt = receipt_outcome.payment
            allocation = next(
                item
                for item in receipt["allocations"]
                if str(item["invoice_id"]) == str(invoice_id)
            )
            return InvoicePaymentRecordOutcome(
                payment={
                    **allocation,
                    "payment_id": receipt["id"],
                    "payment_date": receipt["received_date"],
                    "payment_method": receipt["payment_method"],
                    "reference": receipt.get("reference"),
                    "notes": receipt.get("notes"),
                    "recorded_by": receipt.get("recorded_by"),
                    "idempotency_key": receipt.get("idempotency_key"),
                    "status": receipt["status"],
                },
                replayed=receipt_outcome.replayed,
            )
        except (DatabaseUnavailableError, DatabaseOperationError):
            raise
        except Exception as e:
            logger.error("Failed to record payment: %s", e)
            raise DatabaseOperationError("record payment", e)

    async def get_payments(self, invoice_id: UUID) -> list[dict]:
        """Get all payments for an invoice."""
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get payments")

        try:
            rows = await pool.fetch(
                """
                SELECT ip.*, COALESCE(cp.status, 'legacy') AS payment_status,
                       COALESCE(cp.total_amount, ip.amount) AS receipt_total_amount
                FROM invoice_payments ip
                LEFT JOIN customer_payments cp ON cp.id = ip.payment_id
                WHERE ip.invoice_id = $1
                  AND ip.reversed_at IS NULL
                ORDER BY payment_date DESC
                LIMIT 200
                """,
                invoice_id,
            )
            return [self._payment_row_to_dict(row) for row in rows]
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get payments", e)

    async def get_customer_balance(self, contact_id: UUID, *, as_of: Optional[date] = None) -> dict:
        """One customer's balance, on the derived-facts owner (contract S6).

        ``outstanding_balance`` is the sum of ``amount_owed``, the same figure
        the receivables summary reports for this customer. Test fixtures are
        in none of the aggregates.
        """
        as_of = as_of or date.today()
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get customer balance")

        try:
            row = await pool.fetchrow(
                f"""
                SELECT
                    COALESCE(SUM(i.total_amount) FILTER (
                        WHERE i.status NOT IN ('void', 'draft')), 0) AS total_invoiced,
                    COALESCE(SUM(i.amount_paid) FILTER (
                        WHERE i.status NOT IN ('void', 'draft')), 0) AS total_paid,
                    COALESCE(SUM(facts_owed.amount_owed), 0) AS outstanding_balance,
                    COALESCE(SUM(facts_owed.amount_owed) FILTER (
                        WHERE facts_age.days_past_due > 0), 0) AS amount_overdue,
                    count(*) FILTER (WHERE facts_owed.amount_owed > 0) AS open_invoice_count,
                    COALESCE(MAX(facts_age.days_past_due), 0) AS max_days_past_due
                FROM invoices i {_derived_facts_sql()}
                WHERE i.contact_id = $2 AND NOT facts_state.is_test
                """,
                as_of,
                contact_id,
            )
            return {
                "as_of": as_of.isoformat(),
                "contact_id": str(contact_id),
                "total_invoiced": _money(row["total_invoiced"]),
                "total_paid": _money(row["total_paid"]),
                "outstanding_balance": _money(row["outstanding_balance"]),
                "amount_overdue": _money(row["amount_overdue"]),
                "open_invoice_count": row["open_invoice_count"],
                "max_days_past_due": row["max_days_past_due"],
            }
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get customer balance", e)

    async def get_payment_behavior(self, contact_id: UUID, *, as_of: Optional[date] = None) -> dict:
        """Analyze payment behavior: on-time rate, avg days to pay.

        ``outstanding_balance`` is the sum of ``amount_owed`` from the
        derived-facts owner (contract S6); test fixtures are left out.
        """
        as_of = as_of or date.today()
        pool = self._get_pool()
        if not pool.is_initialized:
            raise DatabaseUnavailableError("get payment behavior")

        try:
            row = await pool.fetchrow(
                f"""
                WITH invoice_stats AS (
                    SELECT
                        i.id,
                        i.due_date,
                        i.status,
                        facts_owed.amount_owed,
                        MIN(p.payment_date) FILTER (
                            WHERE p.payment_id IS NULL
                               OR cp.status IN ('legacy', 'received', 'deposited', 'cleared')
                        ) AS first_payment_date
                    FROM invoices i {_derived_facts_sql()}
                    LEFT JOIN invoice_payments p
                      ON p.invoice_id = i.id AND p.reversed_at IS NULL
                    LEFT JOIN customer_payments cp ON cp.id = p.payment_id
                    WHERE i.contact_id = $2
                      AND i.status NOT IN ('void', 'draft')
                      AND NOT facts_state.is_test
                    GROUP BY i.id, facts_owed.amount_owed
                )
                SELECT
                    COUNT(*) AS total_invoices,
                    COUNT(*) FILTER (WHERE status = 'paid' AND first_payment_date <= due_date) AS paid_on_time,
                    COUNT(*) FILTER (WHERE status = 'paid' AND first_payment_date > due_date) AS paid_late,
                    COALESCE(AVG(first_payment_date - due_date) FILTER (WHERE first_payment_date IS NOT NULL), 0) AS avg_days_to_pay,
                    COALESCE(SUM(amount_owed), 0) AS outstanding_balance
                FROM invoice_stats
                """,
                as_of,
                contact_id,
            )
            return {
                "contact_id": str(contact_id),
                "total_invoices": row["total_invoices"] if row else 0,
                "paid_on_time": row["paid_on_time"] if row else 0,
                "paid_late": row["paid_late"] if row else 0,
                "avg_days_to_pay": float(row["avg_days_to_pay"]) if row else 0,
                "outstanding_balance": _money(row["outstanding_balance"]) if row else 0,
            }
        except DatabaseUnavailableError:
            raise
        except Exception as e:
            raise DatabaseOperationError("get payment behavior", e)

    # -- Helpers ---------------------------------------------------

    async def _recalculate_amount_paid(self, invoice_id: UUID) -> None:
        """Recalculate via the lifecycle-aware receivables ledger."""
        await self._get_receivables_service().recalculate_invoice(invoice_id)

    def _row_to_dict(self, row) -> dict:
        """Convert an invoice database row to a dict."""
        result = dict(row)
        # JSONB fields
        for key in ("line_items",):
            val = result.get(key)
            if val is None:
                result[key] = []
            elif isinstance(val, str):
                try:
                    result[key] = json.loads(val)
                except (json.JSONDecodeError, TypeError):
                    result[key] = []
        for key in ("metadata",):
            val = result.get(key)
            if val is None:
                result[key] = {}
            elif isinstance(val, str):
                try:
                    result[key] = json.loads(val)
                except (json.JSONDecodeError, TypeError):
                    result[key] = {}
        # Convert Decimal to float for JSON serialization
        for key in ("subtotal", "tax_rate", "tax_amount", "discount_amount",
                     "total_amount", "amount_paid", "amount_due", "amount_owed"):
            val = result.get(key)
            if isinstance(val, Decimal):
                result[key] = float(val)
        return result

    def _payment_row_to_dict(self, row) -> dict:
        """Convert a payment database row to a dict."""
        result = dict(row)
        for key in ("metadata",):
            val = result.get(key)
            if val is None:
                result[key] = {}
            elif isinstance(val, str):
                try:
                    result[key] = json.loads(val)
                except (json.JSONDecodeError, TypeError):
                    result[key] = {}
        for key in ("amount",):
            val = result.get(key)
            if isinstance(val, Decimal):
                result[key] = float(val)
        return result


_invoice_repo: Optional[InvoiceRepository] = None


def get_invoice_repo() -> InvoiceRepository:
    """Get the global invoice repository."""
    global _invoice_repo
    if _invoice_repo is None:
        _invoice_repo = InvoiceRepository()
    return _invoice_repo
