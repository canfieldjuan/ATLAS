"""Isolated, opt-in integration proof for the legacy monthly invoice writer.

This module deliberately does not call ``init_database()``.  Its writer tests
admit only a separately armed loopback test database, then confine every real
repository write to a UUID-named schema that is dropped in ``finally``.
"""

from __future__ import annotations

import itertools
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, Iterator
from urllib.parse import urlsplit
from uuid import uuid4

import pytest


_HARNESS_ENABLED_ENV = "ATLAS_LEGACY_MONTHLY_AUTOINVOICE_WRITER_HARNESS"
_HARNESS_DATABASE_URL_ENV = "ATLAS_LEGACY_MONTHLY_AUTOINVOICE_WRITER_TEST_DATABASE_URL"
_HARNESS_DATABASE_NAME = "atlas_receivables_test"
_HARNESS_PORT = 5432
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_HARNESS_MIGRATIONS = (
    "045_invoices.sql",
    "047_invoice_extra_fields.sql",
    "048_customer_services.sql",
    "385_invoices_billing_period_dedup.sql",
)


def _is_harness_armed(value: str | None) -> bool:
    """Accept only the explicit marker that authorizes disposable test writes."""
    return value == "1"


def _writer_harness_invoicing_config() -> Any:
    """Read the test-only harness controls through the canonical config model."""
    from atlas_brain.config import InvoicingConfig

    return InvoicingConfig()


def _validate_writer_harness_database_url(database_url: object) -> str:
    """Return only the deliberately narrow local PostgreSQL harness target."""
    if not isinstance(database_url, str) or not database_url:
        raise ValueError("legacy monthly writer harness database URL is required")

    parsed = urlsplit(database_url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(
            "legacy monthly writer harness database URL has an invalid port"
        ) from exc

    if (
        parsed.scheme != "postgresql"
        or parsed.hostname not in _LOOPBACK_HOSTS
        or port != _HARNESS_PORT
        or parsed.path != f"/{_HARNESS_DATABASE_NAME}"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "legacy monthly writer harness must use the exact loopback "
            "atlas_receivables_test PostgreSQL target"
        )
    return database_url


def _require_writer_harness_database_url() -> str:
    """Skip ordinary local runs; reject an unsafe explicit target before import."""
    harness_config = _writer_harness_invoicing_config()
    if not _is_harness_armed(harness_config.legacy_monthly_writer_harness_opt_in):
        pytest.skip(f"{_HARNESS_ENABLED_ENV}=1 is required for writer-harness tests")
    return _validate_writer_harness_database_url(
        harness_config.legacy_monthly_writer_harness_database_url
    )


def _load_writer_harness_asyncpg(
    importer: Callable[[str], Any] = import_module,
) -> Any:
    """Fail an armed proof if its required PostgreSQL driver is unavailable."""
    try:
        return importer("asyncpg")
    except ImportError:
        harness_config = _writer_harness_invoicing_config()
        if _is_harness_armed(harness_config.legacy_monthly_writer_harness_opt_in):
            pytest.fail(
                "explicitly armed legacy monthly writer harness requires asyncpg"
            )
        pytest.skip("asyncpg is required for legacy monthly writer harness tests")


def _url_from_grammar(
    scheme: str,
    host: str,
    port: int | None,
    path: str,
    suffix: str,
) -> str:
    host_text = f"[{host}]" if ":" in host else host
    port_text = "" if port is None else f":{port}"
    return f"{scheme}://postgres:postgres@{host_text}{port_text}{path}{suffix}"


def test_writer_harness_url_grammar_is_fail_closed() -> None:
    """Generate URL terminals and admit exactly the deliberate safe grammar."""
    schemes = ("postgresql", "postgres", "https", "")
    hosts = tuple(sorted(_LOOPBACK_HOSTS)) + ("db.internal", "localhost.", "0.0.0.0")
    ports = (_HARNESS_PORT, 5433, None)
    paths = (f"/{_HARNESS_DATABASE_NAME}", "/atlas", f"/{_HARNESS_DATABASE_NAME}/extra")
    suffixes = ("", "?sslmode=disable", "#fragment")

    admitted = 0
    for scheme, host, port, path, suffix in itertools.product(
        schemes, hosts, ports, paths, suffixes
    ):
        candidate = _url_from_grammar(scheme, host, port, path, suffix)
        expected_safe = (
            scheme == "postgresql"
            and host in _LOOPBACK_HOSTS
            and port == _HARNESS_PORT
            and path == f"/{_HARNESS_DATABASE_NAME}"
            and suffix == ""
        )
        if expected_safe:
            assert _validate_writer_harness_database_url(candidate) == candidate
            admitted += 1
        else:
            with pytest.raises(ValueError):
                _validate_writer_harness_database_url(candidate)

    assert admitted == len(_LOOPBACK_HOSTS)


def test_writer_harness_opt_in_is_exact() -> None:
    assert _is_harness_armed("1")
    for value in (None, "", "0", "true", "True", "yes", "1 "):
        assert not _is_harness_armed(value)


@pytest.mark.asyncio
async def test_unarmed_harness_stops_before_asyncpg_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unarmed context must skip before it can load a database driver."""
    monkeypatch.delenv(_HARNESS_ENABLED_ENV, raising=False)
    monkeypatch.delenv(_HARNESS_DATABASE_URL_ENV, raising=False)
    asyncpg_loader_calls = 0

    def forbidden_asyncpg_loader() -> Any:
        nonlocal asyncpg_loader_calls
        asyncpg_loader_calls += 1
        raise AssertionError("unarmed harness reached asyncpg import")

    with pytest.raises(pytest.skip.Exception, match=rf"{_HARNESS_ENABLED_ENV}=1"):
        async with _writer_harness_database(asyncpg_loader=forbidden_asyncpg_loader):
            raise AssertionError("unarmed harness opened a context")

    assert asyncpg_loader_calls == 0


def test_writer_harness_settings_use_typed_invoicing_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from atlas_brain.config import InvoicingConfig

    database_url = (
        "postgresql://postgres:postgres@127.0.0.1:5432/atlas_receivables_test"
    )
    monkeypatch.delenv(_HARNESS_ENABLED_ENV, raising=False)
    monkeypatch.delenv(_HARNESS_DATABASE_URL_ENV, raising=False)

    inactive_config = InvoicingConfig(_env_file=None)

    assert inactive_config.legacy_monthly_writer_harness_opt_in == ""
    assert inactive_config.legacy_monthly_writer_harness_database_url == ""

    monkeypatch.setenv(_HARNESS_ENABLED_ENV, "1")
    monkeypatch.setenv(_HARNESS_DATABASE_URL_ENV, database_url)

    config = InvoicingConfig(_env_file=None)

    assert config.legacy_monthly_writer_harness_opt_in == "1"
    assert config.legacy_monthly_writer_harness_database_url == database_url


def test_writer_harness_workflow_enrolls_autonomous_notification_config() -> None:
    """Both workflow triggers must exercise the task's notification config gate."""
    workflow = (
        Path(__file__).parents[1] / ".github/workflows/atlas_invoicing_checks.yml"
    ).read_text(encoding="utf-8")
    entry = '      - "atlas_brain/autonomous/config.py"\n'
    pull_request_paths, separator, push_paths = workflow.partition("  push:\n")

    assert separator == "  push:\n"
    assert entry in pull_request_paths
    assert entry in push_paths


@pytest.mark.asyncio
async def test_unsafe_harness_target_stops_before_asyncpg_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsafe explicit URL cannot progress to the connection-import seam."""
    monkeypatch.setenv(_HARNESS_ENABLED_ENV, "1")
    monkeypatch.setenv(
        _HARNESS_DATABASE_URL_ENV,
        "postgresql://postgres:postgres@db.internal:5432/atlas_receivables_test",
    )

    def forbidden_asyncpg_loader() -> Any:
        raise AssertionError("unsafe harness target reached asyncpg import")

    with pytest.raises(ValueError):
        async with _writer_harness_database(asyncpg_loader=forbidden_asyncpg_loader):
            raise AssertionError("unsafe harness target opened a context")


def test_armed_harness_missing_asyncpg_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_HARNESS_ENABLED_ENV, "1")
    monkeypatch.setenv(
        _HARNESS_DATABASE_URL_ENV,
        "postgresql://postgres:postgres@127.0.0.1:5432/atlas_receivables_test",
    )

    def missing_asyncpg(_module_name: str) -> Any:
        raise ImportError("simulated missing asyncpg")

    with pytest.raises(
        pytest.fail.Exception, match="explicitly armed.*requires asyncpg"
    ):
        _load_writer_harness_asyncpg(missing_asyncpg)


class _SchemaPool:
    """Make real repositories use one disposable schema-scoped connection."""

    is_initialized = True

    def __init__(self, conn: Any, schema: str) -> None:
        self.conn = conn
        self.schema = schema

    async def acquire(self) -> Any:
        await self.conn.execute(f'SET search_path TO "{self.schema}", public')
        return self.conn

    async def release(self, released: Any) -> None:
        assert released is self.conn

    async def _in_schema(self, method: str, query: str, *args: object) -> Any:
        async with self.conn.transaction():
            await self.conn.execute(f'SET LOCAL search_path TO "{self.schema}", public')
            return await getattr(self.conn, method)(query, *args)

    async def execute(self, query: str, *args: object) -> str:
        return await self._in_schema("execute", query, *args)

    async def fetch(self, query: str, *args: object) -> list[Any]:
        return await self._in_schema("fetch", query, *args)

    async def fetchrow(self, query: str, *args: object) -> Any:
        return await self._in_schema("fetchrow", query, *args)

    async def fetchval(self, query: str, *args: object) -> Any:
        return await self._in_schema("fetchval", query, *args)


async def _run_harness_migration(
    pool: _SchemaPool, migrations_dir: Path, migration_name: str
) -> None:
    from atlas_brain.storage.migrations import run_migrations

    await run_migrations(
        pool,
        migrations_dir=migrations_dir,
        only={Path(migration_name).stem},
    )


def test_writer_harness_uses_runner_for_concurrent_dedup_migration() -> None:
    import inspect

    source = inspect.getsource(_writer_harness_database)

    assert 'migration_name == "385_invoices_billing_period_dedup.sql"' in source
    assert "await _run_harness_migration(pool, migrations, migration_name)" in source


@contextmanager
def _bind_harness_database_pool(pool: _SchemaPool) -> Iterator[None]:
    """Bind the real repository singleton to the isolated schema pool."""
    from atlas_brain.storage import database

    previous_pool = database._db_pool
    database._db_pool = pool
    try:
        yield
    finally:
        database._db_pool = previous_pool


@dataclass(frozen=True)
class _WriterHarnessDatabase:
    conn: Any
    schema: str
    pool: _SchemaPool
    database_url: str


@asynccontextmanager
async def _writer_harness_database(
    *, asyncpg_loader: Callable[[], Any] = _load_writer_harness_asyncpg
) -> AsyncIterator[_WriterHarnessDatabase]:
    """Create and always drop one randomly named schema in the safe test DB."""
    database_url = _require_writer_harness_database_url()
    asyncpg = asyncpg_loader()
    schema = f"legacy_monthly_writer_{uuid4().hex}"
    conn = await asyncpg.connect(database_url)
    migrations = Path(__file__).parents[1] / "atlas_brain/storage/migrations"

    try:
        await conn.execute(f'CREATE SCHEMA "{schema}"')
        await conn.execute(f'SET search_path TO "{schema}", public')
        await conn.execute("CREATE TABLE contacts (id UUID PRIMARY KEY)")
        pool = _SchemaPool(conn, schema)
        for migration_name in _HARNESS_MIGRATIONS:
            if migration_name == "385_invoices_billing_period_dedup.sql":
                await _run_harness_migration(pool, migrations, migration_name)
            else:
                await conn.execute(
                    (migrations / migration_name).read_text(encoding="utf-8")
                )
        yield _WriterHarnessDatabase(
            conn=conn,
            schema=schema,
            pool=pool,
            database_url=database_url,
        )
    finally:
        try:
            await conn.execute("SET search_path TO public")
            await conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            await conn.close()


async def _schema_exists(database_url: str, schema: str) -> bool:
    asyncpg = _load_writer_harness_asyncpg()
    conn = await asyncpg.connect(database_url)
    try:
        return bool(
            await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = $1)", schema
            )
        )
    finally:
        await conn.close()


class _HarnessCalendar:
    def __init__(self, events: list[SimpleNamespace]) -> None:
        self.events = events
        self.calls: list[tuple[datetime, datetime, str | None]] = []

    async def list_events(
        self,
        start: datetime,
        end: datetime,
        *,
        calendar_id: str | None = None,
    ) -> list[SimpleNamespace]:
        self.calls.append((start, end, calendar_id))
        return list(self.events)


class _HarnessCRM:
    def __init__(self) -> None:
        self.interactions: list[dict[str, object]] = []

    async def get_contact(self, _contact_id: str) -> dict[str, str]:
        return {
            "full_name": "Horizon Fixture LLC",
            "email": "billing-harness@example.test",
            "phone": "555-0100",
            "address": "1 Fixture Way",
        }

    async def log_interaction(self, **kwargs: object) -> None:
        self.interactions.append(kwargs)


def _confirmed_event(summary: str, event_date: date) -> SimpleNamespace:
    return SimpleNamespace(
        summary=summary,
        start=datetime(
            event_date.year, event_date.month, event_date.day, 16, tzinfo=timezone.utc
        ),
        status="confirmed",
    )


def _scheduled_monthly_task():
    from atlas_brain.storage.models import ScheduledTask

    return ScheduledTask(
        id=uuid4(),
        name="monthly_invoice_generation",
        task_type="builtin",
        schedule_type="cron",
        cron_expression="0 8 1 * *",
        metadata={"billing_month": "2026-04", "notify": False},
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_isolated_legacy_writer_creates_one_draft_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """Exercise the real writer/repositories without ambient data or delivery."""
    database_url = _require_writer_harness_database_url()
    schema: str | None = None

    async with _writer_harness_database() as harness:
        schema = harness.schema
        from atlas_brain.autonomous.tasks import (
            monthly_invoice_generation as task_module,
        )
        from atlas_brain.autonomous.config import autonomous_config
        from atlas_brain.config import settings
        from atlas_brain.services import (
            calendar_provider,
            crm_provider,
            email_provider,
            invoice_pdf,
        )
        from atlas_brain.storage.repositories.customer_service import (
            CustomerServiceRepository,
        )
        from atlas_brain.storage.repositories.invoice import InvoiceRepository
        import httpx

        contact_id = uuid4()
        await harness.conn.execute("INSERT INTO contacts (id) VALUES ($1)", contact_id)

        cleanup = ExitStack()
        request.addfinalizer(cleanup.close)
        cleanup.enter_context(_bind_harness_database_pool(harness.pool))

        service_repo = CustomerServiceRepository()
        invoice_repo = InvoiceRepository()
        calendar = _HarnessCalendar(
            [
                _confirmed_event("Horizon Fixture cleaning", date(2026, 4, 8)),
                _confirmed_event("Horizon Fixture cleaning", date(2026, 4, 8)),
            ]
        )
        crm = _HarnessCRM()
        rendered_invoice_numbers: list[str] = []
        email_factory_calls: list[None] = []
        notification_transport_posts: list[dict[str, Any]] = []

        def render_harness_pdf(rendered_invoice: dict) -> bytes:
            rendered_invoice_numbers.append(rendered_invoice["invoice_number"])
            return b"%PDF-harness"

        def forbidden_email_provider() -> None:
            email_factory_calls.append(None)
            raise AssertionError(
                "review-mode writer attempted to construct an email provider"
            )

        async def forbidden_notification_transport_post(
            *args: Any, **kwargs: Any
        ) -> Any:
            notification_transport_posts.append({"args": args, "kwargs": kwargs})
            raise AssertionError(
                "review-mode writer attempted to post an ntfy notification"
            )

        monkeypatch.setattr(
            calendar_provider, "get_calendar_provider", lambda: calendar
        )
        monkeypatch.setattr(crm_provider, "get_crm_provider", lambda: crm)
        monkeypatch.setattr(invoice_pdf, "render_invoice_pdf", render_harness_pdf)
        monkeypatch.setattr(
            email_provider, "get_email_provider", forbidden_email_provider
        )
        assert autonomous_config.notify_results is True
        monkeypatch.setattr(settings.alerts, "ntfy_enabled", True)
        monkeypatch.setattr(
            httpx.AsyncClient, "post", forbidden_notification_transport_post
        )
        monkeypatch.setattr(settings.invoicing, "enabled", True)
        monkeypatch.setattr(settings.invoicing, "auto_invoice_enabled", True)
        monkeypatch.setattr(settings.invoicing, "auto_invoice_review_mode", True)
        monkeypatch.setattr(settings.invoicing, "auto_invoice_send_email", True)
        monkeypatch.setattr(settings.invoicing, "auto_invoice_due_days", 30)
        monkeypatch.setattr(
            settings.invoicing, "auto_invoice_calendar_id", "harness-calendar"
        )
        monkeypatch.setattr(settings.invoicing, "auto_invoice_save_path", str(tmp_path))

        service = await service_repo.create(
            contact_id=contact_id,
            service_name="Fixture Cleaning",
            rate=125.0,
            calendar_keyword="Horizon Fixture",
            rate_label="Per Visit",
            auto_invoice=True,
        )
        source_ref = f"{service['id']}_2026-04"
        task = _scheduled_monthly_task()

        first = await task_module.run(task)

        assert first["period"] == "2026-04"
        assert first["review_mode"] is True
        assert first["invoices_created"] == 1
        assert first["invoices_sent"] == 0
        assert first["invoices_skipped_dedup"] == 0
        assert first["total_amount"] == 250.0
        assert calendar.calls == [
            (
                datetime(2026, 4, 1, tzinfo=timezone.utc),
                datetime(2026, 5, 1, 6, tzinfo=timezone.utc),
                "harness-calendar",
            )
        ]

        persisted_invoice = await invoice_repo.get_by_source_ref(source_ref)
        assert persisted_invoice is not None
        assert persisted_invoice["status"] == "draft"
        assert persisted_invoice["total_amount"] == 250.0
        assert persisted_invoice["sent_at"] is None
        assert persisted_invoice["sent_via"] is None
        assert persisted_invoice["line_items"] == [
            {
                "date": "04/08/2026",
                "description": "Fixture Cleaning",
                "quantity": 2,
                "unit_price": 125.0,
                "amount": 250.0,
            }
        ]
        assert (
            await harness.conn.fetchval(
                "SELECT COUNT(*) FROM invoices WHERE source_ref = $1", source_ref
            )
            == 1
        )

        service_state = await harness.conn.fetchrow(
            "SELECT last_invoiced_at, next_invoice_date FROM customer_services WHERE id = $1",
            service["id"],
        )
        assert service_state["last_invoiced_at"] == date(2026, 4, 30)
        assert service_state["next_invoice_date"] == date(2026, 5, 1)

        pdf_path = (
            tmp_path
            / "2026"
            / "Horizon Fixture LLC"
            / f"{persisted_invoice['invoice_number']}.pdf"
        )
        assert pdf_path.read_bytes() == b"%PDF-harness"
        assert rendered_invoice_numbers == [persisted_invoice["invoice_number"]]
        assert email_factory_calls == []
        assert notification_transport_posts == []
        assert len(crm.interactions) == 1

        second = await task_module.run(task)

        assert second["invoices_created"] == 0
        assert second["invoices_sent"] == 0
        assert second["invoices_skipped_dedup"] == 1
        assert (
            await harness.conn.fetchval(
                "SELECT COUNT(*) FROM invoices WHERE source_ref = $1", source_ref
            )
            == 1
        )
        assert rendered_invoice_numbers == [persisted_invoice["invoice_number"]]
        assert email_factory_calls == []
        assert notification_transport_posts == []
        assert len(crm.interactions) == 1

        # Restore before the schema context tears down; the finalizer covers failures.
        cleanup.close()

    assert schema is not None
    assert not await _schema_exists(database_url, schema)


class _SyntheticHarnessFailure(Exception):
    """Used only to prove the schema cleanup path executes during a failure."""


@pytest.mark.integration
@pytest.mark.asyncio
async def test_isolated_writer_schema_is_dropped_after_context_failure() -> None:
    database_url = _require_writer_harness_database_url()
    schema: str | None = None

    with pytest.raises(_SyntheticHarnessFailure):
        async with _writer_harness_database() as harness:
            schema = harness.schema
            raise _SyntheticHarnessFailure("force harness cleanup")

    assert schema is not None
    assert not await _schema_exists(database_url, schema)


# --- contract D5, criterion 18: the service dates are the run's record, not
# proof of an invoice. Every service starts with March recorded, as last
# month's run leaves it; an April invoice records 04-30 and 05-01.

_MARCH_RECORDED = (date(2026, 3, 31), date(2026, 4, 1))
_APRIL_RECORDED = (date(2026, 4, 30), date(2026, 5, 1))

# The failures are the database's own: a trigger refuses the write, so the
# real repository raises as it would on a real failure.
_REFUSE_WRITE = """
CREATE FUNCTION refuse_write() RETURNS trigger LANGUAGE plpgsql
AS $$ BEGIN RAISE EXCEPTION 'harness refused this write'; END $$
"""
_REFUSE_INVOICE = """
CREATE TRIGGER refuse_invoice BEFORE INSERT ON invoices FOR EACH ROW
WHEN (NEW.invoice_for LIKE 'Refused %') EXECUTE FUNCTION refuse_write()
"""
_REFUSE_DATES = """
CREATE TRIGGER refuse_dates BEFORE UPDATE ON customer_services FOR EACH ROW
EXECUTE FUNCTION refuse_write()
"""


def _arm_review_mode_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The run in review mode, with no calendar events and no delivery."""
    from atlas_brain.config import settings
    from atlas_brain.services import (
        calendar_provider,
        crm_provider,
        email_provider,
        invoice_pdf,
    )

    def forbidden_email_provider() -> None:
        raise AssertionError("review-mode writer attempted to construct an email provider")

    monkeypatch.setattr(calendar_provider, "get_calendar_provider", lambda: _HarnessCalendar([]))
    monkeypatch.setattr(crm_provider, "get_crm_provider", _HarnessCRM)
    monkeypatch.setattr(invoice_pdf, "render_invoice_pdf", lambda invoice: b"%PDF-harness")
    monkeypatch.setattr(email_provider, "get_email_provider", forbidden_email_provider)
    for name, value in (
        ("enabled", True),
        ("auto_invoice_enabled", True),
        ("auto_invoice_review_mode", True),
        ("auto_invoice_save_path", str(tmp_path)),
    ):
        monkeypatch.setattr(settings.invoicing, name, value)


@asynccontextmanager
async def _dates_schema() -> AsyncIterator[_WriterHarnessDatabase]:
    """One disposable schema, the real repositories bound to it."""
    async with _writer_harness_database() as harness:
        await harness.conn.execute(_REFUSE_WRITE)
        with _bind_harness_database_pool(harness.pool):
            yield harness


async def _customer(harness: _WriterHarnessDatabase) -> Any:
    contact_id = uuid4()
    await harness.conn.execute("INSERT INTO contacts (id) VALUES ($1)", contact_id)
    return contact_id


async def _service(
    harness: _WriterHarnessDatabase,
    contact_id: Any,
    name: str,
    rate_label: str = "Per Month",
    recorded: tuple | None = _MARCH_RECORDED,
) -> Any:
    from atlas_brain.storage.repositories.customer_service import (
        CustomerServiceRepository,
    )

    service = await CustomerServiceRepository().create(
        contact_id=contact_id,
        service_name=name,
        rate=100.0,
        calendar_keyword=name,
        rate_label=rate_label,
        auto_invoice=True,
    )
    if recorded is not None:
        await harness.conn.execute(
            "UPDATE customer_services SET last_invoiced_at = $2, next_invoice_date = $3 WHERE id = $1",
            service["id"],
            *recorded,
        )
    return service["id"]


async def _recorded(harness: _WriterHarnessDatabase, service_id: Any) -> tuple:
    row = await harness.conn.fetchrow(
        "SELECT last_invoiced_at, next_invoice_date FROM customer_services WHERE id = $1",
        service_id,
    )
    return (row["last_invoiced_at"], row["next_invoice_date"])


async def _updated_at(harness: _WriterHarnessDatabase, service_id: Any) -> datetime:
    return await harness.conn.fetchval(
        "SELECT updated_at FROM customer_services WHERE id = $1", service_id
    )


def _skips(result: dict) -> tuple[int, int, int]:
    """(no events, already invoiced, failed to create), as the run reports them."""
    return (
        result["invoices_skipped_no_events"],
        result["invoices_skipped_dedup"],
        len(result["create_failed_details"]),
    )


async def _no_matching_events(harness: _WriterHarnessDatabase):
    """The Per Visit service shares its customer with a billed Per Month one,
    so the customer's bundle is not empty and only the no-events skip stands
    between it and the date writer."""
    customer = await _customer(harness)
    billed = await _service(harness, customer, "Office Cleaning")
    skipped = await _service(harness, customer, "Window Washing", "Per Visit")
    return billed, skipped, (1, 0, 0)


async def _month_invoiced_another_way(harness: _WriterHarnessDatabase):
    from atlas_brain.storage.repositories.invoice import InvoiceRepository

    billed = await _service(harness, await _customer(harness), "Office Cleaning")
    invoiced = await _customer(harness)
    skipped = await _service(harness, invoiced, "Office Cleaning")
    await InvoiceRepository().create(
        customer_name="Other Pipeline Customer",
        due_date=date(2026, 5, 31),
        line_items=[{"description": "April cleaning", "quantity": 1, "unit_price": 100.0}],
        contact_id=invoiced,
        source="eom_commercial_billing",
        billing_period=date(2026, 4, 1),
    )
    return billed, skipped, (0, 1, 0)


async def _invoice_create_fails(harness: _WriterHarnessDatabase):
    """The billed customer comes first: with the skip removed, the refused
    customer's service would be recorded against the invoice before it."""
    billed = await _service(harness, await _customer(harness), "Office Cleaning")
    skipped = await _service(harness, await _customer(harness), "Refused Cleaning")
    await harness.conn.execute(_REFUSE_INVOICE)
    return billed, skipped, (0, 0, 1)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_skipped_month_leaves_service_dates_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Criterion 18. Each skip path runs April in its own schema with a billed
    control: the control's dates move to April, the skipped service's stay at
    March, and the run reports that skip. A month the run invoiced but failed
    to record is criteria 20 and 21."""
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run

    _require_writer_harness_database_url()
    _arm_review_mode_run(monkeypatch, tmp_path)

    for scenario in (_no_matching_events, _month_invoiced_another_way, _invoice_create_fails):
        async with _dates_schema() as harness:
            billed, skipped, skips = await scenario(harness)

            result = await run(_scheduled_monthly_task())

            assert result["invoices_created"] == 1, scenario.__name__
            assert _skips(result) == skips, scenario.__name__
            assert await _recorded(harness, billed) == _APRIL_RECORDED, scenario.__name__
            assert await _recorded(harness, skipped) == _MARCH_RECORDED, scenario.__name__


# --- W1, criterion 19: the writer records a billed month, keeps the two
# dates in step, and never moves them backward.

_DECEMBER_RECORDED = (date(2026, 12, 31), date(2027, 1, 1))
_LEAP_FEBRUARY_RECORDED = (date(2028, 2, 29), date(2028, 3, 1))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_writer_records_a_month_and_never_moves_the_dates_back() -> None:
    """Criterion 19, one writer at a time."""
    from atlas_brain.storage.repositories.customer_service import (
        CustomerServiceRepository,
    )

    _require_writer_harness_database_url()
    writer = CustomerServiceRepository()

    async with _dates_schema() as harness:
        customer = await _customer(harness)
        service = await _service(harness, customer, "Office Cleaning", recorded=None)
        assert await _recorded(harness, service) == (None, None)

        await writer.mark_invoiced(service, date(2026, 4, 1))
        assert await _recorded(harness, service) == _APRIL_RECORDED

        # The same month again, then an older one: nothing changes.
        changed_at = await _updated_at(harness, service)
        for month in (date(2026, 4, 1), date(2026, 3, 1)):
            await writer.mark_invoiced(service, month)
            assert await _recorded(harness, service) == _APRIL_RECORDED, month
            assert await _updated_at(harness, service) == changed_at, month

        # A later month moves both dates forward.
        await writer.mark_invoiced(service, date(2026, 12, 1))
        assert await _recorded(harness, service) == _DECEMBER_RECORDED

        # Any day names its month; a leap February ends on the 29th.
        leap = await _service(harness, customer, "Leap Cleaning", recorded=None)
        await writer.mark_invoiced(leap, date(2028, 2, 17))
        assert await _recorded(harness, leap) == _LEAP_FEBRUARY_RECORDED

        # A month with no following day fails before any write.
        with pytest.raises(OverflowError):
            await writer.mark_invoiced(service, date(9999, 12, 1))
        assert await _recorded(harness, service) == _DECEMBER_RECORDED


async def _until_waiting_on_lock(conn: Any, pid: int) -> None:
    """Return once backend ``pid`` waits on a lock (pg_locks is never cached)."""
    import asyncio

    for _ in range(200):
        if await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE pid = $1 AND NOT granted)", pid
        ):
            return
        await asyncio.sleep(0.05)
    pytest.fail(f"backend {pid} never waited on a lock")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_writers_keep_the_later_month() -> None:
    """Criterion 19, two writers. The real writer records one month inside a
    transaction held open on a second connection; the writer for the other
    month waits on the row lock. After the commit the later month stands,
    whichever writer waited."""
    import asyncio

    from atlas_brain.storage.repositories.customer_service import (
        CustomerServiceRepository,
    )

    database_url = _require_writer_harness_database_url()
    asyncpg = _load_writer_harness_asyncpg()
    writer = CustomerServiceRepository()
    april, march = date(2026, 4, 1), date(2026, 3, 1)

    async with _dates_schema() as harness:
        customer = await _customer(harness)
        for held, waiting in ((april, march), (march, april)):
            service = await _service(harness, customer, f"Cleaning {held}", recorded=None)
            other = await asyncpg.connect(database_url)
            try:
                holding = other.transaction()
                await holding.start()
                with _bind_harness_database_pool(_SchemaPool(other, harness.schema)):
                    await writer.mark_invoiced(service, held)
                held_at = await other.fetchval(
                    f'SELECT updated_at FROM "{harness.schema}".customer_services WHERE id = $1',
                    service,
                )

                waiter = asyncio.create_task(writer.mark_invoiced(service, waiting))
                await _until_waiting_on_lock(other, harness.conn.get_server_pid())
                assert not waiter.done()
                await holding.commit()
                await waiter
            finally:
                await other.close()

            assert await _recorded(harness, service) == _APRIL_RECORDED, held
            if held == april:
                assert await _updated_at(harness, service) == held_at


# --- W2 to W4, criteria 20 to 22: the run records the month right after
# creating the invoice, a rerun records it for the run's own invoice, and
# every failure is reported.


class _RunStopped(BaseException):
    """Stops the run inside the PDF step, as a crash there would."""


@pytest.mark.integration
@pytest.mark.asyncio
async def test_run_records_the_month_right_after_creating_the_invoice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Criterion 20. A run stopped inside the PDF step leaves the month
    recorded, so the record came first. A refused record leaves the invoice
    created and the dates at March, and the run reports the service."""
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run
    from atlas_brain.services import invoice_pdf

    _require_writer_harness_database_url()
    _arm_review_mode_run(monkeypatch, tmp_path)

    def stop_in_pdf(_invoice: dict) -> bytes:
        raise _RunStopped

    async with _dates_schema() as harness:
        service = await _service(harness, await _customer(harness), "Office Cleaning")
        with monkeypatch.context() as stopped:
            stopped.setattr(invoice_pdf, "render_invoice_pdf", stop_in_pdf)
            with pytest.raises(_RunStopped):
                await run(_scheduled_monthly_task())

        assert await harness.conn.fetchval("SELECT COUNT(*) FROM invoices") == 1
        assert await _recorded(harness, service) == _APRIL_RECORDED

    async with _dates_schema() as harness:
        customer = await _customer(harness)
        service = await _service(harness, customer, "Office Cleaning")
        await harness.conn.execute(_REFUSE_DATES)

        result = await run(_scheduled_monthly_task())

        assert result["invoices_created"] == 1
        assert await harness.conn.fetchval("SELECT COUNT(*) FROM invoices") == 1
        assert await _recorded(harness, service) == _MARCH_RECORDED
        assert [
            (d["contact_id"], d["service_id"], d["service"], d["month"])
            for d in result["dates_not_recorded_details"]
        ] == [(str(customer), str(service), "Office Cleaning", "2026-04")]
        assert "harness refused this write" in result["dates_not_recorded_details"][0]["error"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rerun_records_the_month_for_the_runs_own_invoice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Criterion 21. After a refused record, a rerun that is still refused
    reports it again; once the record succeeds, a rerun records April without
    a new invoice. Control: another writer's invoice with the same source
    reference records nothing."""
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import run
    from atlas_brain.storage.repositories.invoice import InvoiceRepository

    _require_writer_harness_database_url()
    _arm_review_mode_run(monkeypatch, tmp_path)

    async with _dates_schema() as harness:
        service = await _service(harness, await _customer(harness), "Office Cleaning")
        await harness.conn.execute(_REFUSE_DATES)
        first = await run(_scheduled_monthly_task())
        assert first["invoices_created"] == 1
        assert len(first["dates_not_recorded_details"]) == 1

        refused_again = await run(_scheduled_monthly_task())
        assert refused_again["invoices_created"] == 0
        assert _skips(refused_again) == (0, 1, 0)
        assert len(refused_again["dates_not_recorded_details"]) == 1
        assert await _recorded(harness, service) == _MARCH_RECORDED

        await harness.conn.execute("DROP TRIGGER refuse_dates ON customer_services")
        rerun = await run(_scheduled_monthly_task())

        assert rerun["invoices_created"] == 0
        assert _skips(rerun) == (0, 1, 0)
        assert rerun["dates_not_recorded_details"] == []
        assert await harness.conn.fetchval("SELECT COUNT(*) FROM invoices") == 1
        assert await _recorded(harness, service) == _APRIL_RECORDED

    async with _dates_schema() as harness:
        customer = await _customer(harness)
        service = await _service(harness, customer, "Office Cleaning")
        await InvoiceRepository().create(
            customer_name="Other Writer Customer",
            due_date=date(2026, 5, 31),
            line_items=[{"description": "April cleaning", "quantity": 1, "unit_price": 100.0}],
            contact_id=customer,
            source="mcp_tool",
            source_ref=f"{service}_2026-04",
        )

        result = await run(_scheduled_monthly_task())

        assert result["invoices_created"] == 0
        assert _skips(result) == (0, 1, 0)
        assert await _recorded(harness, service) == _MARCH_RECORDED


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failures_are_reported_not_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Criterion 22. A run whose only outcome is a failed invoice returns its
    result. The notification names every failed invoice and failed record,
    including next to a created invoice, which once raised KeyError."""
    from atlas_brain.autonomous.tasks.monthly_invoice_generation import (
        _build_notification_lines,
        run,
    )

    _require_writer_harness_database_url()
    _arm_review_mode_run(monkeypatch, tmp_path)

    async with _dates_schema() as harness:
        customer = await _customer(harness)
        await _service(harness, customer, "Refused Cleaning")
        await harness.conn.execute(_REFUSE_INVOICE)
        only_failed = await run(_scheduled_monthly_task())

    assert "_skip_synthesis" not in only_failed
    assert [
        (f["contact_id"], f["services"]) for f in only_failed["create_failed_details"]
    ] == [(str(customer), ["Refused Cleaning"])]
    assert "harness refused this write" in only_failed["create_failed_details"][0]["error"]

    async with _dates_schema() as harness:
        await _invoice_create_fails(harness)
        mixed = await run(_scheduled_monthly_task())
    assert mixed["invoices_created"] == 1

    async with _dates_schema() as harness:
        await _service(harness, await _customer(harness), "Office Cleaning")
        await harness.conn.execute(_REFUSE_DATES)
        unrecorded = await run(_scheduled_monthly_task())

    for result in (only_failed, mixed):
        lines = _build_notification_lines(result)
        assert "INVOICE NOT CREATED (1):" in lines
        assert any(
            line.startswith("  Horizon Fixture LLC [Refused Cleaning]: ")
            and "harness refused this write" in line
            for line in lines
        )
    lines = _build_notification_lines(unrecorded)
    assert any(line.startswith("SERVICE DATES NOT RECORDED (1)") for line in lines)
    assert any(
        line.startswith("  Horizon Fixture LLC: Office Cleaning for 2026-04: ")
        and "harness refused this write" in line
        for line in lines
    )
