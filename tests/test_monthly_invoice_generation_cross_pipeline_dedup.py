"""Monkeypatched unit proof for the legacy monthly writer's cross-pipeline
recurring-invoice dedup (migration 385 / ATLAS #2363).

Deliberately lighter than tests/test_legacy_monthly_autoinvoice_writer_harness.py
(the armed, real-Postgres harness): every dependency run() reaches is faked, so
this proves only that run() calls get_by_contact_and_period per bundle and
skips-without-creating on a hit, not the SQL/index behavior itself -- that is
proven separately, against a real database, in
tests/test_invoice_repository.py::test_real_postgres_billing_period_dedup_scoping_and_void_exclusion.

The same harness proves which months the run records on a service's dates
(test_skipped_month_leaves_service_dates_unchanged, contract D5).
"""

from __future__ import annotations

from datetime import date
from uuid import UUID, uuid4

import pytest


class _FakeCalendarProvider:
    async def list_events(self, start, end, calendar_id=None):
        return []


class _FakeCRMProvider:
    async def get_contact(self, contact_id):
        return {"full_name": "Test Customer", "email": None, "phone": None, "address": None}


class _FakeServiceRepo:
    def __init__(self, services):
        self._services = services
        self.list_active_calls = 0
        self.mark_invoiced_calls: list[tuple] = []
        self.mark_invoiced_error: Exception | None = None

    async def list_active(self, auto_invoice_only=True):
        self.list_active_calls += 1
        return self._services

    async def mark_invoiced(self, service_id, invoiced_date, next_date=None):
        self.mark_invoiced_calls.append((service_id, invoiced_date, next_date))
        if self.mark_invoiced_error is not None:
            raise self.mark_invoiced_error


class _FakeInvoiceRepo:
    def __init__(
        self,
        cross_pipeline_hits,
        *,
        raises_for: frozenset[str] = frozenset(),
        create_raises_for: frozenset[str] = frozenset(),
        recurring_ready: bool = True,
        recurring_ready_error: Exception | None = None,
    ):
        self._cross_pipeline_hits = cross_pipeline_hits
        self._raises_for = raises_for
        self._create_raises_for = create_raises_for
        self._created_by_source_ref: dict[str, dict] = {}
        self._recurring_ready = recurring_ready
        self._recurring_ready_error = recurring_ready_error
        self.recurring_dedup_ready_calls = 0
        self.get_by_contact_and_period_calls: list[tuple[str, str]] = []
        self.create_calls: list[dict] = []

    async def recurring_dedup_ready(self):
        self.recurring_dedup_ready_calls += 1
        if self._recurring_ready_error is not None:
            raise self._recurring_ready_error
        return self._recurring_ready

    async def get_by_source_ref(self, source_ref):
        return self._created_by_source_ref.get(source_ref)

    async def get_by_contact_and_period(self, contact_id, billing_period):
        key = (str(contact_id), billing_period)
        self.get_by_contact_and_period_calls.append(key)
        if str(contact_id) in self._raises_for:
            raise RuntimeError("transient read error")
        return self._cross_pipeline_hits.get(key)

    async def create(self, **kwargs):
        if str(kwargs["contact_id"]) in self._create_raises_for:
            raise RuntimeError("insert failed")
        self.create_calls.append(kwargs)
        invoice = {
            "id": uuid4(),
            "invoice_number": f"INV-TEST-{len(self.create_calls)}",
            "total_amount": 100.0,
        }
        self._created_by_source_ref[kwargs["source_ref"]] = invoice
        return invoice


def _per_month_service(*, contact_id: UUID, name: str, keyword: str) -> dict:
    return {
        "id": uuid4(),
        "contact_id": contact_id,
        "service_name": name,
        "rate": 100.0,
        "rate_label": "Per Month",
        "calendar_keyword": keyword,
        "tax_rate": 0.0,
        "auto_invoice": True,
    }


def _scheduled_task(period: str):
    from atlas_brain.storage.models import ScheduledTask

    return ScheduledTask(
        id=uuid4(),
        name="monthly_invoice_generation",
        task_type="builtin",
        schedule_type="cron",
        cron_expression="0 8 1 * *",
        metadata={"billing_month": period},
    )


def _patch_run_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    services: list[dict],
    fake_inv_repo: _FakeInvoiceRepo,
) -> _FakeServiceRepo:
    from atlas_brain.config import settings
    import atlas_brain.services.calendar_provider as calendar_provider_mod
    import atlas_brain.services.crm_provider as crm_provider_mod
    import atlas_brain.storage.repositories.customer_service as customer_service_mod
    import atlas_brain.storage.repositories.invoice as invoice_repo_mod

    fake_svc_repo = _FakeServiceRepo(services)
    monkeypatch.setattr(settings.invoicing, "enabled", True)
    monkeypatch.setattr(settings.invoicing, "auto_invoice_enabled", True)
    monkeypatch.setattr(settings.invoicing, "auto_invoice_review_mode", True)
    monkeypatch.setattr(settings.invoicing, "auto_invoice_save_path", str(tmp_path))
    monkeypatch.setattr(
        calendar_provider_mod, "get_calendar_provider", lambda: _FakeCalendarProvider()
    )
    monkeypatch.setattr(crm_provider_mod, "get_crm_provider", lambda: _FakeCRMProvider())
    monkeypatch.setattr(
        customer_service_mod,
        "get_customer_service_repo",
        lambda: fake_svc_repo,
    )
    monkeypatch.setattr(invoice_repo_mod, "get_invoice_repo", lambda: fake_inv_repo)
    return fake_svc_repo


@pytest.mark.asyncio
async def test_legacy_writer_fails_closed_when_task_level_dedup_schema_not_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
):
    """The standalone monthly task owns its own writer fence, separate from
    startup. If the task-level repository reports the recurring dedup schema
    unavailable, the run must stop before loading services or writing invoices.
    """
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run

    fake_inv_repo = _FakeInvoiceRepo({}, recurring_ready=False)
    fake_svc_repo = _patch_run_dependencies(
        monkeypatch,
        tmp_path,
        services=[
            _per_month_service(
                contact_id=uuid4(), name="Office Cleaning", keyword="Blocked Co"
            )
        ],
        fake_inv_repo=fake_inv_repo,
    )

    result = await run(_scheduled_task("2026-04"))

    assert result == {
        "_skip_synthesis": (
            "Recurring invoice dedup schema is unavailable; "
            "skipping monthly invoice generation for 2026-04"
        )
    }
    assert fake_inv_repo.recurring_dedup_ready_calls == 1
    assert fake_svc_repo.list_active_calls == 0
    assert fake_inv_repo.get_by_contact_and_period_calls == []
    assert fake_inv_repo.create_calls == []


@pytest.mark.asyncio
async def test_legacy_writer_fails_closed_when_task_level_dedup_schema_check_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
):
    """A task-level readiness exception is unknown schema state, so it must
    stop before any invoice lookup/create side effects happen.
    """
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run

    fake_inv_repo = _FakeInvoiceRepo(
        {},
        recurring_ready_error=RuntimeError("catalog unavailable"),
    )
    fake_svc_repo = _patch_run_dependencies(
        monkeypatch,
        tmp_path,
        services=[
            _per_month_service(
                contact_id=uuid4(), name="Office Cleaning", keyword="Blocked Co"
            )
        ],
        fake_inv_repo=fake_inv_repo,
    )

    result = await run(_scheduled_task("2026-04"))

    assert result == {
        "_skip_synthesis": (
            "Recurring invoice dedup schema could not be verified; "
            "skipping monthly invoice generation for 2026-04"
        )
    }
    assert fake_inv_repo.recurring_dedup_ready_calls == 1
    assert fake_svc_repo.list_active_calls == 0
    assert fake_inv_repo.get_by_contact_and_period_calls == []
    assert fake_inv_repo.create_calls == []


@pytest.mark.asyncio
async def test_legacy_writer_skips_contact_the_new_pipeline_already_invoiced(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
):
    """One contact already invoiced by the new pipeline for this period is
    skipped without a create() call; a second, un-invoiced contact in the
    same run is created normally -- the negative control proving the check
    discriminates per contact, run inline in the same pass."""
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run

    already_invoiced_contact = uuid4()
    fresh_contact = uuid4()
    period = "2026-04"

    services = [
        _per_month_service(
            contact_id=already_invoiced_contact,
            name="Office Cleaning", keyword="Already Invoiced Co",
        ),
        _per_month_service(
            contact_id=fresh_contact,
            name="Office Cleaning", keyword="Fresh Co",
        ),
    ]
    fake_inv_repo = _FakeInvoiceRepo(
        cross_pipeline_hits={
            (str(already_invoiced_contact), period): {
                "source": "eom_commercial_billing",
                "invoice_number": "INV-2026-Apr-0099",
            },
        },
    )
    _patch_run_dependencies(
        monkeypatch,
        tmp_path,
        services=services,
        fake_inv_repo=fake_inv_repo,
    )

    result = await run(_scheduled_task(period))

    assert result["invoices_created"] == 1
    assert result["invoices_skipped_dedup"] == 1
    assert len(fake_inv_repo.create_calls) == 1
    assert fake_inv_repo.create_calls[0]["contact_id"] == fresh_contact

    # The pre-check ran for BOTH contacts, not only the one that hit.
    assert set(fake_inv_repo.get_by_contact_and_period_calls) == {
        (str(already_invoiced_contact), period),
        (str(fresh_contact), period),
    }


@pytest.mark.asyncio
async def test_legacy_writer_fails_closed_when_cross_pipeline_check_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
):
    """Codex finding #8 (round 3): a quarantined historical collision is
    protected only by invoices_billing_period_reservations, not by the
    partial unique index (both leave billing_period = NULL). So unlike the
    pre-existing get_by_source_ref check -- whose own failure mode is safe,
    backstopped by a real DB constraint either way -- a transient error from
    get_by_contact_and_period must skip this contact this run (fail closed),
    not fall through to create() (fail open), which would admit the exact
    unprotected duplicate the reservation table exists to prevent. Negative
    control: a second, healthy contact in the same run still creates
    normally -- the failure is per-contact, not a run-wide abort."""
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import (
        _build_notification_lines,
        run,
    )

    flaky_contact = uuid4()
    healthy_contact = uuid4()
    period = "2026-04"

    services = [
        _per_month_service(
            contact_id=flaky_contact,
            name="Office Cleaning", keyword="Flaky Co",
        ),
        _per_month_service(
            contact_id=healthy_contact,
            name="Office Cleaning", keyword="Healthy Co",
        ),
    ]
    fake_inv_repo = _FakeInvoiceRepo(
        cross_pipeline_hits={},
        raises_for=frozenset({str(flaky_contact)}),
    )
    _patch_run_dependencies(
        monkeypatch,
        tmp_path,
        services=services,
        fake_inv_repo=fake_inv_repo,
    )

    result = await run(_scheduled_task(period))

    assert result["invoices_created"] == 1
    assert result["invoices_skipped_dedup"] == 0
    assert result["invoices_skipped_dedup_check_failed"] == 1
    assert result["dedup_check_failed_details"] == [
        {
            "contact_id": str(flaky_contact),
            "customer": str(flaky_contact),
            "services": ["Office Cleaning"],
            "error": "transient read error",
        }
    ]
    assert len(fake_inv_repo.create_calls) == 1
    assert fake_inv_repo.create_calls[0]["contact_id"] == healthy_contact
    assert flaky_contact not in {c["contact_id"] for c in fake_inv_repo.create_calls}
    lines = _build_notification_lines(result)
    assert "DEDUP CHECK FAILED (1) -- invoice writes skipped:" in lines
    assert f"  {flaky_contact} [Office Cleaning]: transient read error" in lines


@pytest.mark.asyncio
async def test_legacy_writer_bills_to_the_billing_address_when_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
):
    """Migration 400: run() addresses the invoice to billing_address, and a
    contact without one keeps its service address -- both contacts in one
    run, so the second is the negative control."""
    import atlas_brain.services.crm_provider as crm_provider_mod
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run

    billed_contact = uuid4()
    plain_contact = uuid4()
    contacts = {
        str(billed_contact): {
            "full_name": "Milano & Grunloh Engineers",
            "email": None,
            "phone": None,
            "address": "1 Service Site Rd",
            "billing_address": "114 W Washington Ave, Effingham, IL 62401",
        },
        str(plain_contact): {
            "full_name": "Plain Customer",
            "email": None,
            "phone": None,
            "address": "9 Home St",
            "billing_address": None,
        },
    }

    class _BillToCRMProvider:
        async def get_contact(self, contact_id):
            return contacts[str(contact_id)]

    fake_inv_repo = _FakeInvoiceRepo({})
    _patch_run_dependencies(
        monkeypatch,
        tmp_path,
        services=[
            _per_month_service(
                contact_id=billed_contact, name="Office Cleaning", keyword="Milano"
            ),
            _per_month_service(
                contact_id=plain_contact, name="Office Cleaning", keyword="Plain"
            ),
        ],
        fake_inv_repo=fake_inv_repo,
    )
    monkeypatch.setattr(
        crm_provider_mod, "get_crm_provider", lambda: _BillToCRMProvider()
    )

    result = await run(_scheduled_task("2026-11"))

    assert result["invoices_created"] == 2
    by_contact = {call["contact_id"]: call for call in fake_inv_repo.create_calls}
    assert by_contact[billed_contact]["customer_name"] == "Milano & Grunloh Engineers"
    assert by_contact[billed_contact]["customer_address"] == (
        "114 W Washington Ave, Effingham, IL 62401"
    )
    assert by_contact[plain_contact]["customer_address"] == "9 Home St"


# --- contract D5: the service dates are the run's record, not proof of an invoice

PERIOD = "2026-04"
# What the run writes for April: its last day, and the first day of May.
APRIL_RECORDED = (date(2026, 4, 30), date(2026, 5, 1))


def _per_visit_service(*, contact_id: UUID, name: str, keyword: str) -> dict:
    return {**_per_month_service(contact_id=contact_id, name=name, keyword=keyword),
            "rate_label": "Per Visit"}


def _per_visit_service_without_events():
    """One customer, two services, no calendar events. The Per Month service
    bills; the Per Visit one has nothing to bill. Sharing the customer keeps
    the Per Visit service out of the empty-bundle skip, so only the
    no-events skip stands between it and the date writer."""
    customer = uuid4()
    monthly = _per_month_service(contact_id=customer, name="Office Cleaning", keyword="Both Co")
    per_visit = _per_visit_service(contact_id=customer, name="Window Washing", keyword="Both Co Glass")
    return [monthly, per_visit], _FakeInvoiceRepo({}), per_visit, [monthly]


def _month_invoiced_another_way():
    invoiced, fresh = uuid4(), uuid4()
    skipped = _per_month_service(contact_id=invoiced, name="Office Cleaning", keyword="Invoiced Co")
    billed = _per_month_service(contact_id=fresh, name="Office Cleaning", keyword="Fresh Co")
    repo = _FakeInvoiceRepo({
        (str(invoiced), PERIOD): {"source": "eom_commercial_billing", "invoice_number": "INV-TEST-0099"},
    })
    return [skipped, billed], repo, skipped, [billed]


def _invoice_create_fails():
    """The billed customer comes first: with the skip removed, the failed
    customer's services would be recorded against the invoice before it."""
    fine, failing = uuid4(), uuid4()
    billed = _per_month_service(contact_id=fine, name="Office Cleaning", keyword="Fine Co")
    skipped = _per_month_service(contact_id=failing, name="Office Cleaning", keyword="Failing Co")
    repo = _FakeInvoiceRepo({}, create_raises_for=frozenset({str(failing)}))
    return [billed, skipped], repo, skipped, [billed]


@pytest.mark.asyncio
async def test_skipped_month_leaves_service_dates_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
):
    """Criterion 18. Each skip path leaves the skipped service out of
    mark_invoiced, while a service billed in the same run has its dates
    moved to April (the control). Then the unrecorded path: the invoice is
    created, recording its dates fails, and a rerun skips the invoice
    without recording them."""
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run

    for scenario in (
        _per_visit_service_without_events,
        _month_invoiced_another_way,
        _invoice_create_fails,
    ):
        services, inv_repo, skipped, billed = scenario()
        svc_repo = _patch_run_dependencies(
            monkeypatch, tmp_path, services=services, fake_inv_repo=inv_repo,
        )

        result = await run(_scheduled_task(PERIOD))

        assert result["invoices_created"] == 1, scenario.__name__
        assert svc_repo.mark_invoiced_calls == [
            (svc["id"], *APRIL_RECORDED) for svc in billed
        ], scenario.__name__
        assert skipped["id"] not in {call[0] for call in svc_repo.mark_invoiced_calls}

    # The unrecorded path.
    service = _per_month_service(contact_id=uuid4(), name="Office Cleaning", keyword="Unrecorded Co")
    inv_repo = _FakeInvoiceRepo({})
    svc_repo = _patch_run_dependencies(
        monkeypatch, tmp_path, services=[service], fake_inv_repo=inv_repo,
    )
    svc_repo.mark_invoiced_error = RuntimeError("database went away")

    first = await run(_scheduled_task(PERIOD))

    assert first["invoices_created"] == 1
    assert len(inv_repo.create_calls) == 1
    assert svc_repo.mark_invoiced_calls == [(service["id"], *APRIL_RECORDED)]

    # The rerun could record the dates now; it never tries.
    svc_repo.mark_invoiced_error = None
    rerun = await run(_scheduled_task(PERIOD))

    assert rerun["invoices_created"] == 0
    assert rerun["invoices_skipped_dedup"] == 1
    assert len(inv_repo.create_calls) == 1
    assert len(svc_repo.mark_invoiced_calls) == 1
