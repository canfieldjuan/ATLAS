"""Tests for source impact ledger mapping across service, API, and MCP layers.

Everything that exists to prove a SQL filter runs against a real Postgres: the
tests are marked ``integration`` and skip unless
``ATLAS_MIGRATION_TEST_DATABASE_URL`` names a disposable database. Each test
gets its own schema, built from the repository's own migrations.
"""

from __future__ import annotations

import csv
import io
import json
import os
import uuid
from pathlib import Path

import pytest
import pytest_asyncio

from atlas_brain.api import b2b_dashboard
from atlas_brain.mcp.b2b import pipeline as mcp_pipeline
from atlas_brain.services.b2b.source_impact import (
    _compute_coverage_ratio,
    build_source_impact_ledger,
    get_consumer_wiring_baseline,
    summarize_source_field_baseline,
)
from atlas_brain.services.scraping.capabilities import (
    get_all_capabilities,
    get_capability,
)
from atlas_brain.storage.database import get_db_pool

DATABASE_URL_ENV = "ATLAS_MIGRATION_TEST_DATABASE_URL"
_MIGRATIONS_DIR = (
    Path(__file__).resolve().parents[1] / "atlas_brain" / "storage" / "migrations"
)
_MIGRATIONS = (
    "055_b2b_reviews.sql",
    "056_b2b_scrape_targets.sql",
    "111_scrape_telemetry.sql",
    "277_b2b_review_cross_source_dedup.sql",
)


@pytest.fixture
def process_pool():
    """The process-wide ``DatabasePool``, unconnected, put back as found."""
    pool = get_db_pool()
    saved = (pool._pool, pool._initialized)
    pool._pool, pool._initialized = None, False
    try:
        yield pool
    finally:
        pool._pool, pool._initialized = saved


@pytest_asyncio.fixture
async def atlas_db(process_pool):
    """The process-wide pool on a private schema of a disposable database."""
    asyncpg = pytest.importorskip("asyncpg")
    database_url = os.getenv(DATABASE_URL_ENV)
    if not database_url:
        pytest.skip(f"{DATABASE_URL_ENV} is not configured")

    schema = f"atlas_source_impact_{uuid.uuid4().hex}"
    admin = await asyncpg.connect(database_url)
    pool = process_pool
    try:
        await admin.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        pool._pool = await asyncpg.create_pool(
            database_url,
            min_size=1,
            max_size=2,
            server_settings={"search_path": f"{schema},public"},
        )
        pool._initialized = True
        for name in _MIGRATIONS:
            await pool.execute((_MIGRATIONS_DIR / name).read_text())
        yield pool
    finally:
        await pool.close()
        await admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await admin.close()


async def _seed_scrapes(pool) -> None:
    """Three sources inside a 7-day window, plus rows only a wider window sees."""
    targets = {}
    for source, slug, enabled in (
        ("g2", "acme", True),
        ("g2", "acme-legacy", False),
        ("capterra", "acme", True),
        ("reddit", "acme", True),
    ):
        targets[(source, slug)] = await pool.fetchval(
            """
            INSERT INTO b2b_scrape_targets (source, vendor_name, product_slug, enabled)
            VALUES ($1, 'Acme', $2, $3)
            RETURNING id
            """,
            source,
            slug,
            enabled,
        )
    rows = (
        # source, status, days_ago, captcha_attempts, captcha_solve_ms, block_type, proxy
        ("g2", "success", 1, 0, None, None, "datacenter"),
        ("g2", "success", 1, 0, None, None, "datacenter"),
        ("g2", "blocked", 1, 2, 400, "captcha", "residential"),
        ("capterra", "failed", 1, 0, None, None, "none"),
        ("reddit", "success", 1, 0, None, None, "none"),
        ("g2", "success", 10, 0, None, None, "datacenter"),
        ("capterra", "success", 40, 0, None, None, "none"),
    )
    for source, status, days_ago, attempts, solve_ms, block_type, proxy in rows:
        await pool.execute(
            """
            INSERT INTO b2b_scrape_log
                (target_id, source, status, reviews_found, reviews_inserted,
                 duration_ms, proxy_type, captcha_attempts, captcha_solve_ms,
                 block_type, started_at)
            VALUES ($1, $2, $3, 10, 5, 1000, $4, $5, $6, $7,
                    NOW() - make_interval(days => $8))
            """,
            targets[(source, "acme")],
            source,
            status,
            proxy,
            attempts,
            solve_ms,
            block_type,
            days_ago,
        )


async def _seed_reviews(pool) -> None:
    """Five current trustradius reviews (four enriched) and one reddit review.

    A stale review and a cross-source duplicate are added to prove the window
    and the duplicate filter keep them out of the counts.
    """

    async def insert(source, *, status="enriched", title=None, company=None,
                     enrichment=None, days_ago=1, duplicate_of=None):
        return await pool.fetchval(
            """
            INSERT INTO b2b_reviews
                (dedup_key, source, vendor_name, review_text, reviewer_title,
                 reviewer_company, enrichment, enrichment_status, imported_at,
                 duplicate_of_review_id)
            VALUES ($1, $2, 'Acme', 'text', $3, $4, $5::jsonb, $6,
                    NOW() - make_interval(days => $7), $8)
            RETURNING id
            """,
            uuid.uuid4().hex,
            source,
            title,
            company,
            json.dumps(enrichment) if enrichment is not None else None,
            status,
            days_ago,
            duplicate_of,
        )

    classified = {"content_classification": "review"}
    first = await insert(
        "trustradius",
        title="VP Ops",
        company="Acme",
        enrichment={
            **classified,
            "competitors_mentioned": ["Globex"],
            "pain_category": "pricing",
            "support_escalation": True,
            "reviewer_context": {"decision_maker": True},
        },
    )
    await insert(
        "trustradius",
        title="Analyst",
        enrichment={**classified, "pain_category": "support"},
    )
    await insert(
        "trustradius",
        enrichment={**classified, "competitors_mentioned": ["Initech"]},
    )
    await insert("trustradius", title="Engineer", enrichment=classified)
    await insert("trustradius", status="pending", title="Buyer", company="Acme")
    await insert("trustradius", title="Stale", enrichment=classified, days_ago=200)
    await insert(
        "trustradius", title="Copy", enrichment=classified, duplicate_of=first
    )
    await insert("reddit", status="pending")


def _assert_trustradius_baseline(row: dict) -> None:
    assert row["source"] == "trustradius"
    assert row["enrichment_rate"] == 0.8
    assert row["coverage"]["title"] == 0.75
    assert row["coverage"]["competitors"] == 0.5
    assert row["coverage"]["content_classification"] == 1.0
    assert row["coverage"]["support_escalation"] == 0.25
    assert row["coverage_of_total_reviews"]["title"] == 0.8
    assert row["coverage_of_total_reviews"]["content_classification"] == 0.8
    assert row["raw_counts"]["title_rows"] == 3
    assert row["raw_counts_of_total_reviews"]["title_rows"] == 4
    assert row["raw_counts"]["pain_rows"] == 2
    assert row["raw_counts"]["support_escalation_rows"] == 1


def test_build_source_impact_ledger_highlights_getapp_recovery():
    ledger = build_source_impact_ledger(source="getapp")

    assert ledger["summary"]["total_sources"] == 1
    entry = ledger["sources"][0]
    assert entry["source"] == "getapp"
    assert entry["expansion_stage"] == "recover_zero_row_core_source"
    assert "scrape_coverage" in entry["work_type"]
    assert "accounts" in entry["target_pools"]
    assert "watchlists_accounts_in_motion" in entry["expected_consumers"]
    assert entry["operational_status"] == "infra_blocked"


def test_build_source_impact_ledger_exposes_quality_tier_alongside_source_family():
    ledger = build_source_impact_ledger(source="trustpilot")

    entry = ledger["sources"][0]
    assert entry["source_family"] == "community_signal"
    assert entry["scrape_data_quality"] == "verified"


def test_build_source_impact_ledger_marks_slashdot_as_deferred_inventory():
    ledger = build_source_impact_ledger(source="slashdot")

    assert ledger["summary"]["deferred_inventory_sources"] == ["slashdot"]
    entry = ledger["sources"][0]
    assert entry["source"] == "slashdot"
    assert entry["operational_status"] == "deferred_inventory"
    assert entry["expansion_stage"] == "deferred_conditional_inventory"


def test_consumer_wiring_baseline_flags_mixed_consumers():
    baseline = get_consumer_wiring_baseline()

    assert baseline["baseline_mode"] == "static_code_inventory"
    assert baseline["measured"] is False
    assert baseline["summary"]["total_consumers"] >= 5
    assert baseline["summary"]["mixed_consumers"] >= 1
    accounts = next(
        consumer
        for consumer in baseline["consumers"]
        if consumer["consumer"] == "b2b_accounts_in_motion"
    )
    assert accounts["legacy_fallback"] is True


def test_compute_coverage_ratio_keeps_three_decimal_precision():
    assert _compute_coverage_ratio(1, 3) == 0.333


@pytest.mark.integration
async def test_summarize_source_field_baseline_counts_real_rows(atlas_db):
    await _seed_reviews(atlas_db)

    named = await summarize_source_field_baseline(
        atlas_db, window_days=30, source="trustradius"
    )
    everything = await summarize_source_field_baseline(atlas_db, window_days=30)

    assert named["summary"]["total_sources"] == 1
    assert named["summary"]["total_reviews"] == 5
    _assert_trustradius_baseline(named["rows"][0])
    assert [row["source"] for row in everything["rows"]] == ["trustradius", "reddit"]
    assert everything["summary"]["total_reviews"] == 6
    assert everything["summary"]["total_enriched_reviews"] == 4


@pytest.mark.integration
async def test_dashboard_source_health_filters_by_source(atlas_db):
    await _seed_scrapes(atlas_db)

    blank = await b2b_dashboard.get_source_health(window_days=7, source="   ")
    named = await b2b_dashboard.get_source_health(window_days=7, source=" G2 ")

    assert {s["source"] for s in blank["sources"]} == {"g2", "capterra", "reddit"}
    assert blank["summary"]["total_sources"] == 3
    assert blank["summary"]["total_scrapes"] == 5
    assert [s["source"] for s in named["sources"]] == ["g2"]
    g2 = named["sources"][0]
    assert (g2["total_scrapes"], g2["success_count"], g2["blocked_count"]) == (3, 2, 1)
    assert g2["active_targets"] == 1
    assert g2["trend"]["prev_window_scrapes"] == 1
    assert g2 == next(s for s in blank["sources"] if s["source"] == "g2")


@pytest.mark.integration
async def test_dashboard_source_telemetry_filters_by_source(atlas_db):
    await _seed_scrapes(atlas_db)

    blank = await b2b_dashboard.get_source_telemetry(
        window_days=7, source="   ", user=None
    )
    named = await b2b_dashboard.get_source_telemetry(
        window_days=7, source="G2", user=None
    )

    assert {s["source"] for s in blank["sources"]} == {"g2", "capterra", "reddit"}
    assert blank["total_sources"] == 3
    assert named["total_sources"] == 1
    g2 = named["sources"][0]
    assert g2["source"] == "g2"
    assert g2["total_scrapes"] == 3
    assert g2["captcha"]["total_attempts"] == 2
    assert g2["blocks"]["captcha"] == 1
    assert g2["proxy_usage"] == {"datacenter": 2, "residential": 1, "none": 0}


@pytest.mark.integration
async def test_dashboard_telemetry_timeline_filters_by_source(atlas_db):
    await _seed_scrapes(atlas_db)

    blank = await b2b_dashboard.get_telemetry_timeline(days=14, source="   ", user=None)
    named = await b2b_dashboard.get_telemetry_timeline(
        days=14, source="Capterra", user=None
    )

    assert blank["source_filter"] is None
    assert sum(point["total_scrapes"] for point in blank["timeline"]) == 6
    assert blank["data_points"] == 2
    assert named["source_filter"] == "capterra"
    assert [point["total_scrapes"] for point in named["timeline"]] == [1]
    assert named["timeline"][0]["success_rate"] == 0.0


@pytest.mark.integration
async def test_dashboard_export_source_health_filters_by_source(atlas_db):
    await _seed_scrapes(atlas_db)

    async def export(source):
        response = await b2b_dashboard.export_source_health(
            window_days=7, source=source
        )
        assert response.media_type == "text/csv"
        body = "".join([chunk async for chunk in response.body_iterator])
        return list(csv.DictReader(io.StringIO(body)))

    blank = await export("   ")
    named = await export("Reddit")

    assert {row["source"] for row in blank} == {"g2", "capterra", "reddit"}
    assert [(row["source"], row["total_scrapes"]) for row in named] == [("reddit", "1")]


async def test_dashboard_source_routes_reject_invalid_source_before_db_touch(process_pool):
    # The real pool, unconnected: a route that reached for the database would
    # answer 503, so a 400 proves validation ran first.
    assert not process_pool.is_initialized

    cases = [
        lambda: b2b_dashboard.get_source_health(window_days=7, source="invalid-source"),
        lambda: b2b_dashboard.get_source_telemetry(window_days=7, source="invalid-source", user=None),
        lambda: b2b_dashboard.get_telemetry_timeline(days=14, source="invalid-source", user=None),
        lambda: b2b_dashboard.export_source_health(window_days=7, source="invalid-source"),
    ]

    for call in cases:
        with pytest.raises(b2b_dashboard.HTTPException) as exc:
            await call()
        assert exc.value.status_code == 400

    with pytest.raises(b2b_dashboard.HTTPException) as exc:
        await b2b_dashboard.get_source_health(window_days=7, source="g2")
    assert exc.value.status_code == 503


async def test_dashboard_source_capabilities_normalizes_source():
    everything = await b2b_dashboard.list_source_capabilities(source="   ", user=None)
    named = await b2b_dashboard.list_source_capabilities(source=" Reddit ", user=None)

    all_caps = get_all_capabilities()
    assert everything["total"] == len(all_caps) > 1
    assert [entry["source"] for entry in everything["sources"]] == sorted(all_caps)
    assert named == {
        "source": "reddit",
        "capabilities": get_capability("reddit").to_dict(),
    }


async def test_dashboard_source_impact_ledger_normalizes_blank_source():
    result = await b2b_dashboard.get_source_impact_ledger(
        source="   ",
        window_days=45,
        include_field_baseline=False,
        include_consumer_wiring=False,
        user=None,
    )

    assert result["source_filter"] is None
    assert result["impact_summary"] == build_source_impact_ledger(source=None)["summary"]
    assert result["impact_summary"]["total_sources"] > 1
    assert result["field_baseline"] is None
    assert result["consumer_wiring"] is None


@pytest.mark.integration
async def test_dashboard_source_impact_ledger_includes_field_baseline(atlas_db):
    await _seed_reviews(atlas_db)

    result = await b2b_dashboard.get_source_impact_ledger(
        source="TrustRadius",
        window_days=45,
        user=None,
    )

    assert result["impact_summary"]["total_sources"] == 1
    assert result["sources"][0]["source"] == "trustradius"
    assert result["field_baseline"]["summary"]["total_sources"] == 1
    _assert_trustradius_baseline(result["field_baseline"]["rows"][0])
    assert result["consumer_wiring"]["summary"]["mixed_consumers"] >= 1


@pytest.mark.integration
async def test_mcp_source_impact_ledger_returns_json_payload(atlas_db):
    await _seed_reviews(atlas_db)

    raw = await mcp_pipeline.get_source_impact_ledger(source="trustradius")

    data = json.loads(raw)
    assert data["success"] is True
    assert data["impact_summary"]["total_sources"] == 1
    assert data["sources"][0]["source"] == "trustradius"
    _assert_trustradius_baseline(data["field_baseline"]["rows"][0])
