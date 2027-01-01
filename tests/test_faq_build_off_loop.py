"""A FAQ run and a deflection report run do their blocking work off the loop.

Contract: plans/PR-FAQ-Build-Off-Loop-Contract.md (N1 to N5, C1 to C9).

Real services, real normalize, build and report functions. Each of the three
functions is wrapped in a pass-through that records the thread it ran on and
can hold it open or make it raise; the tests assert on that thread and on the
result, never on the arguments. The draft table is an in-memory repository.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import pytest

from extracted_content_pipeline import faq_deflection_report as report_module
from extracted_content_pipeline import ticket_faq_markdown as faq_module
from extracted_content_pipeline.campaign_ports import TenantScope
from extracted_content_pipeline.campaign_source_adapters import (
    source_rows_to_campaign_opportunities,
)
from extracted_content_pipeline.faq_deflection_report import (
    DEFAULT_DEFLECTION_REPORT_TITLE,
    FAQDeflectionReportService,
    build_deflection_report_artifact,
)
from extracted_content_pipeline.ticket_faq_markdown import (
    TicketFAQMarkdownService,
    build_ticket_faq_markdown,
)

WAIT_SECONDS = 20.0
SCOPE = TenantScope(account_id="acct-1")
TARGET_MODE = "vendor_retention"
NORMALIZE = "source_rows_to_campaign_opportunities"
BUILD = "build_ticket_faq_markdown"
REPORT = "build_deflection_report_artifact"


def _rows(*topics, per_topic=4):
    return [
        {
            "source_type": "support_ticket",
            "source_id": f"{topic.replace(' ', '-')}-{n}",
            "source_title": f"How do I {topic}?",
            "text": f"How do I {topic}? It stopped working after the last update.",
        }
        for topic in topics
        for n in range(per_topic)
    ]


ROWS = _rows("reset password", "export invoice csv", "cancel subscription")


class _Steps:
    """Where each blocking step ran, and switches to hold or fail one."""

    def __init__(self):
        self.threads: dict[str, list[int]] = {NORMALIZE: [], BUILD: [], REPORT: []}
        self.hold: str | None = None
        self.entered = threading.Event()
        self.gate = threading.Event()
        self.fails: dict[str, Exception] = {}
        self.finished = 0


@pytest.fixture
def steps(monkeypatch):
    state = _Steps()

    def spy(module, name):
        real = getattr(module, name)

        def run(*args, **kwargs):
            state.threads[name].append(threading.get_ident())
            if state.hold == name:
                state.entered.set()
                assert state.gate.wait(WAIT_SECONDS)
            try:
                if name in state.fails:
                    raise state.fails[name]
                return real(*args, **kwargs)
            finally:
                state.finished += 1

        monkeypatch.setattr(module, name, run)

    spy(faq_module, NORMALIZE)
    spy(faq_module, BUILD)
    spy(report_module, REPORT)
    yield state
    # Let a thread that a test left blocked finish.
    state.gate.set()


class _DraftTable:
    """In-memory stand-in for the Postgres draft table."""

    def __init__(self):
        self.saved: list = []
        self.save_threads: list[int] = []

    async def save_drafts(self, drafts, *, scope):
        self.save_threads.append(threading.get_ident())
        self.saved.extend(drafts)
        return [f"faq-{len(self.saved)}"]


class _UnitVectorPort:
    """An embedding port with no model: every text gets the same vector."""

    def embed_texts(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _CountingExecutor(ThreadPoolExecutor):
    def __init__(self):
        super().__init__(max_workers=4)
        self.submitted = 0

    def submit(self, *args, **kwargs):
        self.submitted += 1
        return super().submit(*args, **kwargs)


async def _run(service, rows=ROWS, **kwargs):
    return await service.generate(
        scope=SCOPE, target_mode=TARGET_MODE, source_material=rows, **kwargs
    )


def _direct(service, rows=ROWS, *, embedding_port=None):
    """The synchronous functions called in order, as a script would."""
    loaded = source_rows_to_campaign_opportunities(
        rows, target_mode=TARGET_MODE, max_text_chars=service.config.max_text_chars
    )
    return build_ticket_faq_markdown(
        loaded.opportunities,
        title=service.config.title,
        max_items=service.config.max_items,
        max_evidence_per_item=service.config.max_evidence_per_item,
        source_types=service.config.source_types,
        embedding_port=embedding_port,
    )


async def _until(condition, what):
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.002)


# -- C1, C2 (N1): normalize and build are off the event loop ------------------


async def test_a_run_with_no_port_normalizes_and_builds_off_the_event_loop(steps):
    loop_thread = threading.get_ident()

    result = await _run(TicketFAQMarkdownService())

    assert len(result.items) == 3
    assert len(steps.threads[NORMALIZE]) == 1
    assert len(steps.threads[BUILD]) == 1
    assert steps.threads[NORMALIZE][0] != loop_thread
    assert steps.threads[BUILD][0] != loop_thread


async def test_a_run_with_a_port_normalizes_and_builds_off_the_event_loop(steps):
    loop_thread = threading.get_ident()

    await _run(TicketFAQMarkdownService(), embedding_port=_UnitVectorPort())

    assert steps.threads[NORMALIZE][0] != loop_thread
    assert steps.threads[BUILD][0] != loop_thread


# -- C3 (N1): the loop keeps serving during a no-port build -------------------


async def test_another_coroutine_finishes_while_a_no_port_build_is_running(steps):
    steps.hold = BUILD
    run = asyncio.create_task(_run(TicketFAQMarkdownService()))
    await _until(steps.entered.is_set, "the build to start")

    async def other_work():
        await asyncio.sleep(0)
        return "served"

    assert await asyncio.wait_for(other_work(), WAIT_SECONDS) == "served"
    assert not run.done()

    steps.gate.set()
    result = await asyncio.wait_for(run, WAIT_SECONDS)
    assert len(result.items) == 3


# -- C4 (N2): the report artifact is built off the event loop -----------------


async def test_a_report_run_builds_its_artifact_off_the_event_loop(steps):
    loop_thread = threading.get_ident()

    artifact = await _run(FAQDeflectionReportService())

    assert artifact.markdown
    assert len(steps.threads[REPORT]) == 1
    assert steps.threads[REPORT][0] != loop_thread
    assert steps.threads[NORMALIZE][0] != loop_thread
    assert steps.threads[BUILD][0] != loop_thread


# -- C5 (N3): the run returns what the synchronous functions return -----------


@pytest.mark.parametrize("port", [None, _UnitVectorPort()], ids=["no-port", "port"])
async def test_the_run_equals_the_synchronous_functions_called_in_order(port):
    service = TicketFAQMarkdownService()

    result = await _run(service, embedding_port=port)
    direct = _direct(service, embedding_port=port)

    assert len(result.items) >= 1
    assert result.markdown == direct.markdown
    assert result.items == direct.items
    assert result.output_checks == direct.output_checks
    assert result.source_count == direct.source_count
    assert result.ticket_source_count == direct.ticket_source_count


async def test_the_report_run_equals_the_report_built_directly():
    faq_service = TicketFAQMarkdownService()

    artifact = await _run(FAQDeflectionReportService(faq_service))
    direct = build_deflection_report_artifact(
        artifact.faq_result, title=DEFAULT_DEFLECTION_REPORT_TITLE
    )

    assert artifact.markdown == direct.markdown
    assert artifact.summary == direct.summary
    assert artifact.report_model == direct.report_model
    assert len(artifact.faq_result.items) == 3


# -- C6 (N5, F1): errors reach the caller unchanged ---------------------------


async def test_a_bad_argument_raises_before_any_worker_thread_starts(steps):
    executor = _CountingExecutor()
    asyncio.get_running_loop().set_default_executor(executor)

    with pytest.raises(ValueError, match="max_text_chars must be positive"):
        await _run(TicketFAQMarkdownService(), max_text_chars=0)

    assert executor.submitted == 0
    assert steps.threads[NORMALIZE] == []


@pytest.mark.parametrize("step", [NORMALIZE, BUILD])
async def test_a_step_that_raises_reaches_the_caller_and_saves_no_draft(steps, step):
    drafts = _DraftTable()
    failure = RuntimeError(f"{step} failed")
    steps.fails[step] = failure

    with pytest.raises(RuntimeError) as raised:
        await _run(TicketFAQMarkdownService(ticket_faqs=drafts))

    assert raised.value is failure
    assert drafts.saved == []


async def test_a_report_step_that_raises_reaches_the_caller_and_the_draft_stays(
    steps,
):
    # The report service awaits the FAQ run, draft save included, before it
    # builds the artifact, so the draft is already saved when this fails.
    drafts = _DraftTable()
    failure = RuntimeError("report failed")
    steps.fails[REPORT] = failure
    service = FAQDeflectionReportService(TicketFAQMarkdownService(ticket_faqs=drafts))

    with pytest.raises(RuntimeError) as raised:
        await _run(service)

    assert raised.value is failure
    assert len(drafts.saved) == 1


# -- C7 (F2): a run cancelled mid-build ---------------------------------------


async def test_a_run_cancelled_mid_build_saves_nothing_and_the_next_run_works(steps):
    drafts = _DraftTable()
    service = TicketFAQMarkdownService(ticket_faqs=drafts)
    steps.hold = BUILD
    run = asyncio.create_task(_run(service))
    await _until(steps.entered.is_set, "the build to start")

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    steps.hold = None
    steps.gate.set()
    # Normalize finished before the build was held; the build makes two.
    await _until(lambda: steps.finished == 2, "the abandoned build to finish")
    assert drafts.saved == []

    result = await _run(service)
    assert len(result.items) == 3
    assert len(drafts.saved) == 1
    assert result.saved_ids == ("faq-1",)


async def test_a_report_run_cancelled_in_its_artifact_step_keeps_the_saved_draft(
    steps,
):
    drafts = _DraftTable()
    service = FAQDeflectionReportService(TicketFAQMarkdownService(ticket_faqs=drafts))
    steps.hold = REPORT
    run = asyncio.create_task(_run(service))
    await _until(steps.entered.is_set, "the artifact step to start")

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    steps.gate.set()
    await _until(lambda: steps.finished == 3, "the abandoned step to finish")
    assert len(drafts.saved) == 1


# -- C8 (I1): the draft is saved on the event loop ----------------------------


async def test_the_draft_is_saved_on_the_event_loop_after_the_build(steps):
    loop_thread = threading.get_ident()
    drafts = _DraftTable()

    result = await _run(TicketFAQMarkdownService(ticket_faqs=drafts))

    assert drafts.save_threads == [loop_thread]
    assert steps.threads[BUILD][0] != loop_thread
    assert drafts.saved[0].markdown == result.markdown


# -- C9: several runs at once -------------------------------------------------


async def test_concurrent_no_port_runs_each_return_their_own_result():
    service = TicketFAQMarkdownService()
    inputs = [
        _rows("reset password", "export invoice csv"),
        _rows("cancel subscription", "change billing email", "upgrade plan seats"),
        _rows("import contacts"),
        _rows("rotate api key", "invite a teammate"),
    ]

    results = await asyncio.gather(*(_run(service, rows) for rows in inputs))

    for rows, result in zip(inputs, results, strict=True):
        alone = _direct(service, rows)
        assert result.markdown == alone.markdown
        assert result.items == alone.items
    assert len({result.markdown for result in results}) == len(inputs)
