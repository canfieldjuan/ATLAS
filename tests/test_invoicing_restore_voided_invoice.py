"""restore_voided_invoice: put back an invoice voided after it was emailed.

Accepted contract: plans/PR-Invoicing-Restore-Voided-Invoice.md. Every test
runs the published MCP tool (or its dependency function, for the CRM note)
against the real InvoiceRepository and receivables ledger on a throwaway
schema inside ATLAS_RECEIVABLES_TEST_DATABASE_URL. Gmail is the one external
boundary: a real GmailTransport talks to an httpx MockTransport that serves
Gmail API message resources, so the transport's own Sent-label, timestamp and
field-mask code runs. Every refusal compares the invoice row before and after.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from atlas_brain.mcp import invoicing_server
from atlas_brain.storage.repositories import invoice as invoice_repo_mod
from atlas_brain.tools.gmail import GmailTransport

pytestmark = pytest.mark.integration

MIGRATIONS = Path(__file__).parents[1] / "atlas_brain/storage/migrations"
SENT_MS = "1783000000000"  # 2026-07-02T14:26:40Z
SENT_AT = datetime.fromtimestamp(int(SENT_MS) / 1000, tz=timezone.utc)
NUMBER = "INV-2026-Jun-0210"


def _message(mid, *, subject="", filenames=(), labels=("SENT",), internal=SENT_MS, to="AP <ap@example.test>"):
    body = {
        "id": mid,
        "threadId": f"thread-{mid}",
        "labelIds": list(labels),
        "payload": {
            "filename": "",
            "headers": [
                {"name": "Subject", "value": subject},
                {"name": "To", "value": to},
                {"name": "Message-ID", "value": f"<{mid}@mail.example.test>"},
            ],
            "parts": [{"filename": "", "parts": [{"filename": ""}]}]
            + [{"filename": name} for name in filenames],
        },
    }
    if internal is not None:
        body["internalDate"] = internal
    return body


class _GmailApi:
    """Serves Gmail message resources and records every request."""

    def __init__(self):
        self.messages: dict[str, object] = {}
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.method == "GET", "restore must never send or draft mail"
        assert request.url.params["format"] == "full"
        assert "payload(headers" in request.url.params["fields"]
        mid = request.url.path.rsplit("/", 1)[-1]
        found = self.messages.get(mid)
        if isinstance(found, int):
            return httpx.Response(found, json={"error": {"code": found}})
        if found is None:
            return httpx.Response(404, json={"error": {"code": 404}})
        return httpx.Response(200, json=found)


@pytest.fixture
async def ledger():
    asyncpg = pytest.importorskip("asyncpg")
    database_url = os.environ.get("ATLAS_RECEIVABLES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_RECEIVABLES_TEST_DATABASE_URL not set")

    import atlas_brain.storage.database as db_module
    from atlas_brain.storage.database import DatabasePool
    from atlas_brain.storage.migrations import run_migrations

    schema = f"restore_voided_{uuid4().hex}"
    admin = await asyncpg.connect(database_url)
    pool = None
    previous_pool = db_module._db_pool
    previous_transport = invoicing_server._sent_evidence_transport
    previous_repo = invoice_repo_mod._invoice_repo
    try:
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        await admin.execute(f'SET search_path TO "{schema}"')
        await admin.execute("CREATE TABLE contacts (id UUID PRIMARY KEY)")
        for name in (
            "045_invoices.sql",
            "047_invoice_extra_fields.sql",
            "344_receivables_payments.sql",
            "345_receivables_event_key_lookup.sql",
            "368_receivables_payment_check_metadata.sql",
            "369_receivables_payment_receipt_outbox.sql",
        ):
            await admin.execute((MIGRATIONS / name).read_text(encoding="utf-8"))
        wrapped = DatabasePool()
        pool = await asyncpg.create_pool(
            database_url, min_size=1, max_size=3, server_settings={"search_path": schema}
        )
        wrapped._pool = pool
        wrapped._initialized = True
        await run_migrations(
            wrapped, migrations_dir=MIGRATIONS, only={"385_invoices_billing_period_dedup"}
        )
        db_module._db_pool = wrapped
        invoice_repo_mod._invoice_repo = None

        gmail = _GmailApi()
        transport = GmailTransport()
        transport._access_token = "test-access-token"
        transport._token_expires = time.time() + 3600
        transport._client = httpx.AsyncClient(transport=httpx.MockTransport(gmail.handler))
        invoicing_server._sent_evidence_transport = lambda: transport

        contact = uuid4()
        await pool.execute("INSERT INTO contacts (id) VALUES ($1)", contact)
        yield {"pool": pool, "gmail": gmail, "transport": transport, "contact": contact}
        assert all(r.method == "GET" for r in gmail.requests)
        await transport.close()
    finally:
        invoicing_server._sent_evidence_transport = previous_transport
        invoice_repo_mod._invoice_repo = previous_repo
        db_module._db_pool = previous_pool
        if pool is not None:
            await pool.close()
        try:
            await admin.execute("SET search_path TO public")
            await admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            await admin.close()


async def _seed(ledger, *, number=NUMBER, status="void", source="monthly_auto", period="2026-06",
                due=date(2026, 7, 16), total="1776.00", tax_rate="0", discount="0", legacy_null=False,
                contact=None, metadata=None) -> UUID:
    invoice_id = uuid4()
    await ledger["pool"].execute(
        """
        INSERT INTO invoices (
            id, invoice_number, contact_id, customer_name, customer_email, line_items,
            subtotal, tax_rate, discount_amount, total_amount, due_date, status, source,
            billing_period, billing_period_legacy_null, voided_at, void_reason, metadata
        ) VALUES ($1, $2, $3, 'Restore Test Co', 'ap@example.test',
                  '[{"description": "Cleaning", "quantity": 1, "unit_price": 1776, "amount": 1776.0}]',
                  $4::numeric, $5::numeric, $6::numeric, $4::numeric, $7, $8::varchar, $9, $10, $11,
                  CASE WHEN $8::varchar = 'void' THEN now() END,
                  CASE WHEN $8::varchar = 'void' THEN 'Atlas auto-draft' END, $12::jsonb)
        """,
        invoice_id, number, contact or ledger["contact"], total, tax_rate, discount, due, status,
        source, period, legacy_null, json.dumps(metadata or {}),
    )
    return invoice_id


async def _row(ledger, invoice_id) -> dict:
    return dict(await ledger["pool"].fetchrow("SELECT * FROM invoices WHERE id = $1", invoice_id))


async def _restore(**arguments) -> dict:
    arguments = {"invoice_id": NUMBER, "gmail_message_id": "m1", "reason": "Emailed from Gmail",
                 "idempotency_key": f"key-{uuid4()}", **arguments}
    try:
        result = await invoicing_server.mcp.call_tool("restore_voided_invoice", arguments)
    except ToolError as exc:
        return {"success": False, "error": str(exc)}
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


async def _assert_refused(ledger, invoice_id, code, *, says="", **arguments):
    before = await _row(ledger, invoice_id)
    result = await _restore(**arguments)
    assert result["success"] is False and result.get("code") == code, result
    assert says in result["error"], result
    assert await _row(ledger, invoice_id) == before


async def test_restore_with_subject_evidence(ledger):
    invoice_id = await _seed(ledger)
    ledger["gmail"].messages["m1"] = _message("m1", subject=f"Invoice {NUMBER} - Effingham Office Maids")

    result = await _restore()

    assert result["success"] is True and result["replayed"] is False, result
    assert result["status"] == "overdue" and result["matched_in"] == "subject"
    assert result["recipient_matches_customer"] is True
    row = await _row(ledger, invoice_id)
    assert (row["status"], row["sent_at"], row["sent_via"]) == ("overdue", SENT_AT, "gmail")
    assert row["voided_at"] is None and row["void_reason"] is None
    (entry,) = json.loads(row["metadata"])["restorations"]
    assert entry["previous"]["status"] == "void" and entry["previous"]["void_reason"] == "Atlas auto-draft"
    assert entry["previous"]["voided_at"] is not None
    assert entry["evidence"]["gmail_message_id"] == "m1" and entry["evidence"]["sent_at"] == SENT_AT.isoformat()
    assert entry["evidence"]["rfc_message_id"] == "<m1@mail.example.test>"


async def test_restore_with_attachment_evidence(ledger):
    invoice_id = await _seed(ledger, due=date(2099, 1, 31))
    ledger["gmail"].messages["m1"] = _message(
        "m1", subject="Corrected Invoices - May & June", filenames=(f"{NUMBER}.pdf",), to="other@example.test"
    )

    result = await _restore()

    assert result["success"] is True and result["matched_in"] == "attachment", result
    assert result["recipient_matches_customer"] is False
    assert (await _row(ledger, invoice_id))["status"] == "sent"


@pytest.mark.parametrize(
    "subject, filenames, accepted",
    [
        (f"Invoice {NUMBER}1", (), False),
        ("", (f"X{NUMBER}.pdf",), False),
        ("", (f"{NUMBER}-2.pdf",), False),
        ("", (f"{NUMBER.lower()}.pdf",), True),
        (f"[{NUMBER}]", (), True),
    ],
    ids=["longer-number", "letter-prefix", "dash-suffix", "lowercase-pdf", "bracketed-subject"],
)
async def test_restore_invoice_number_token_boundaries(ledger, subject, filenames, accepted):
    invoice_id = await _seed(ledger)
    ledger["gmail"].messages["m1"] = _message("m1", subject=subject, filenames=filenames)
    if accepted:
        assert (await _restore())["success"] is True
    else:
        await _assert_refused(ledger, invoice_id, "evidence_mismatch")


@pytest.mark.parametrize(
    "message, message_id, says",
    [
        (_message("m1", subject=NUMBER, labels=("INBOX",)), "m1", "not in Sent mail"),
        (_message("m1", subject=NUMBER, internal=None), "m1", "missing its timestamp"),
        (_message("m1", subject=NUMBER, internal="17830x"), "m1", "missing its timestamp"),
        (500, "m1", "the Gmail lookup failed"),
        (None, "m1", "was not found"),
        (_message("m1", subject=NUMBER), "../m1", "id is invalid"),
    ],
    ids=["not-in-sent", "no-timestamp", "bad-timestamp", "gmail-error", "not-found", "unsafe-id"],
)
async def test_restore_refuses_without_sent_evidence(ledger, message, message_id, says):
    invoice_id = await _seed(ledger)
    if message is not None:
        ledger["gmail"].messages["m1"] = message
    await _assert_refused(
        ledger, invoice_id, "no_sent_evidence", says=says, gmail_message_id=message_id
    )


@pytest.mark.parametrize("status", ["draft", "sent", "paid"])
async def test_restore_refuses_non_void(ledger, status):
    invoice_id = await _seed(ledger, status=status)
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    await _assert_refused(ledger, invoice_id, "not_void")


async def test_restore_respects_recurring_period_index(ledger):
    invoice_id = await _seed(ledger)
    other = await _seed(ledger, number="INV-2026-Jun-0999", status="sent")
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    await _assert_refused(ledger, invoice_id, "period_conflict")

    await ledger["pool"].execute("UPDATE invoices SET status = 'void' WHERE id = $1", other)
    assert (await _restore())["success"] is True


async def test_restore_respects_period_reservation(ledger):
    invoice_id = await _seed(ledger)
    await _seed(
        ledger, number="INV-LEGACY-1", status="sent", period=None, legacy_null=True,
        metadata={"billing_period_backfill_collision": "true",
                  "billing_period_backfill_candidate_period": "2026-06"},
    )
    await ledger["pool"].execute(
        "INSERT INTO invoices_billing_period_reservations (contact_id, billing_period) VALUES ($1, '2026-06')",
        ledger["contact"],
    )
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    await _assert_refused(ledger, invoice_id, "period_reserved")

    await ledger["pool"].execute("DELETE FROM invoices_billing_period_reservations")
    assert (await _restore())["success"] is True


async def test_restore_respects_legacy_period_guard(ledger):
    invoice_id = await _seed(ledger, period=None, legacy_null=True)
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    await _assert_refused(ledger, invoice_id, "legacy_quarantine")


async def test_restore_with_corrected_line_items(ledger):
    invoice_id = await _seed(ledger, total="1968.00", tax_rate="0.1", discount="5")
    before = invoice_repo_mod.InvoiceRepository()._row_to_dict(
        await ledger["pool"].fetchrow("SELECT * FROM invoices WHERE id = $1", invoice_id)
    )
    lines = [{"description": "Bathroom cleaning (corrected)", "quantity": 16, "unit_price": 105}]
    expected = invoice_repo_mod._price_lines(before, [dict(line) for line in lines])
    ledger["gmail"].messages["m1"] = _message("m1", filenames=(f"{NUMBER}.pdf",))

    result = await _restore(line_items=lines)

    assert result["success"] is True, result
    row = await _row(ledger, invoice_id)
    assert float(row["total_amount"]) == float(expected.total) == 1843.0
    (entry,) = json.loads(row["metadata"])["restorations"]
    assert (entry["old_total"], entry["new_total"]) == (1968.0, 1843.0)
    assert entry["new_line_items"][0]["amount"] == 1680.0


@pytest.mark.parametrize(
    "line_items",
    [[{"description": "x", "unit_price": "NaN"}], [{"unit_price": 1}] * 101, []],
    ids=["non-finite", "too-many", "empty"],
)
async def test_restore_rejects_invalid_line_items(ledger, line_items):
    invoice_id = await _seed(ledger)
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    before = await _row(ledger, invoice_id)
    result = await _restore(line_items=line_items)
    assert result["success"] is False and (result.get("code") in (None, "invalid_line_items")), result
    assert await _row(ledger, invoice_id) == before
    assert not ledger["gmail"].requests


async def test_restore_rejects_blank_reason(ledger):
    invoice_id = await _seed(ledger)
    await _assert_refused(ledger, invoice_id, "invalid_request", reason="   ")


async def test_restore_idempotent_replay_and_conflict(ledger):
    invoice_id = await _seed(ledger)
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    first = await _restore(idempotency_key="restore-1")
    after_first = await _row(ledger, invoice_id)

    replay = await _restore(idempotency_key="restore-1")

    assert replay["success"] is True and replay["replayed"] is True
    assert {k: v for k, v in replay.items() if k != "replayed"} == {
        k: v for k, v in first.items() if k != "replayed"
    }
    assert await _row(ledger, invoice_id) == after_first
    await _assert_refused(ledger, invoice_id, "idempotency_conflict",
                          idempotency_key="restore-1", reason="A different reason")


async def test_restored_invoice_accepts_payment_allocation(ledger):
    invoice_id = await _seed(ledger)
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    assert (await _restore())["success"] is True

    await invoice_repo_mod.get_invoice_repo().record_payment(
        invoice_id, amount=1776.0, payment_method="check", idempotency_key="pay-1"
    )

    row = await _row(ledger, invoice_id)
    assert row["status"] == "paid" and float(row["amount_due"]) == 0.0


async def test_restore_void_restore_round_trip(ledger):
    invoice_id = await _seed(ledger)
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    assert (await _restore(idempotency_key="first"))["success"] is True
    voided = await invoicing_server.mcp.call_tool("mark_void", {"invoice_id": NUMBER, "reason": "again"})
    assert json.loads((voided[0] if isinstance(voided, tuple) else voided)[0].text)["success"] is True
    assert (await _row(ledger, invoice_id))["status"] == "void"

    assert (await _restore(idempotency_key="second"))["success"] is True
    entries = json.loads((await _row(ledger, invoice_id))["metadata"])["restorations"]
    assert [e["idempotency_key"] for e in entries] == ["first", "second"]
    assert entries[1]["previous"]["void_reason"] == "again"


async def test_restore_logs_one_crm_note_and_replay_logs_none(ledger):
    await _seed(ledger)
    ledger["gmail"].messages["m1"] = _message("m1", subject=NUMBER)
    notes = []

    async def crm_logger(contact_id, interaction_type, summary):
        notes.append((contact_id, interaction_type, summary))

    for _ in range(2):
        result = json.loads(
            await invoicing_server._restore_voided_invoice_with_dependencies(
                repo=invoice_repo_mod.get_invoice_repo(), transport=ledger["transport"],
                crm_logger=crm_logger, invoice_id=NUMBER, gmail_message_id="m1",
                reason="Emailed from Gmail", idempotency_key="crm-1",
            )
        )
        assert result["success"] is True
    assert notes == [(str(ledger["contact"]), "invoice", f"Invoice {NUMBER} restored from void: Emailed from Gmail")]
