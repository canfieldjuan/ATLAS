"""A FAQ run with an embedding port keeps the model off the event loop.

Contract: plans/PR-Embedding-FAQ-Load-Off-Loop-Contract.md (L1 to L6, C1 to C10).

Only the third-party ``sentence_transformers`` package is replaced, and the
draft table by an in-memory repository. The FAQ service, the FAQ builder, the
host port, the provider and the embedding service are the real ones.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import sys
import threading
import time
import types
from unittest.mock import patch

import numpy as np
import pytest

from atlas_brain._content_ops_infrastructure import (
    CONTENT_OPS_FAQ_EMBEDDING_MODEL,
    build_content_ops_faq_embedding_port,
)
from atlas_brain._content_ops_services import _build_ticket_faq_service
from extracted_content_pipeline.campaign_ports import TenantScope
from extracted_content_pipeline.campaign_source_adapters import (
    source_rows_to_campaign_opportunities,
)
from extracted_content_pipeline.ticket_faq_markdown import (
    TicketFAQMarkdownService,
    build_ticket_faq_markdown,
)

DIM = 8
WAIT_SECONDS = 20.0
ADAPTER_LOGGER = "atlas.content_ops.infrastructure"
SCOPE = TenantScope(account_id="acct-1")
TARGET_MODE = "vendor_retention"
ROWS = [
    {
        "source_type": "support_ticket",
        "support_ticket_cluster": "auto-alpha",
        "support_ticket_cluster_source": "token_set",
        "source_id": "auto-1",
        "source_title": "Provider metadata failed",
        "text": "Enterprise access fails after provider change",
    },
    {
        "source_type": "support_ticket",
        "support_ticket_cluster": "auto-beta",
        "support_ticket_cluster_source": "token_set",
        "source_id": "auto-2",
        "source_title": "Directory login failed",
        "text": "Company login error after directory update",
    },
]


class _Package:
    """What the stand-in package was asked to do, and switches to steer it."""

    def __init__(self):
        self.construct_threads: list[int] = []
        self.encode_threads: list[int] = []
        self.construct_gate = threading.Event()
        self.construct_gate.set()
        self.construct_entered = threading.Event()
        self.construct_fails_with: Exception | None = None
        self.encode_gate = threading.Event()
        self.encode_gate.set()
        self.encode_entered = threading.Event()
        self.encode_fails_with: Exception | None = None
        self.encode_seconds = 0.0
        self.encodes_finished = 0
        self.encodes_in_flight = 0
        self.most_encodes_in_flight = 0
        self.count_lock = threading.Lock()


@pytest.fixture
def package():
    state = _Package()

    class _Model:
        """Stand-in for ``sentence_transformers.SentenceTransformer``.

        Text ``n`` of a batch gets a vector that leans a little further from
        the first axis, so the two tickets land close enough to be merged.
        """

        device = "cpu"

        def __init__(self, model_name, **kwargs):
            state.construct_threads.append(threading.get_ident())
            state.construct_entered.set()
            assert state.construct_gate.wait(WAIT_SECONDS)
            if state.construct_fails_with is not None:
                raise state.construct_fails_with

        def get_sentence_embedding_dimension(self):
            return DIM

        def encode(self, texts, **kwargs):
            with state.count_lock:
                state.encode_threads.append(threading.get_ident())
                state.encodes_in_flight += 1
                state.most_encodes_in_flight = max(
                    state.most_encodes_in_flight, state.encodes_in_flight
                )
            try:
                state.encode_entered.set()
                assert state.encode_gate.wait(WAIT_SECONDS)
                time.sleep(state.encode_seconds)
                if state.encode_fails_with is not None:
                    raise state.encode_fails_with
                return np.stack([self._vector(n) for n in range(len(texts))])
            finally:
                with state.count_lock:
                    state.encodes_in_flight -= 1
                    state.encodes_finished += 1

        @staticmethod
        def _vector(position):
            vector = np.zeros(DIM, dtype=np.float32)
            vector[0] = 1.0
            vector[1] = 0.01 * position
            return vector / float(np.linalg.norm(vector))

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _Model
    with patch.dict(sys.modules, {"sentence_transformers": module}):
        yield state
        # Let a thread that a test left blocked finish before the stand-in goes.
        state.construct_gate.set()
        state.encode_gate.set()


class _DraftTable:
    """In-memory stand-in for the Postgres draft table."""

    def __init__(self):
        self.saved: list = []

    async def save_drafts(self, drafts, *, scope):
        self.saved.extend(drafts)
        return [f"faq-{len(self.saved)}"]


def _service(*, drafts=None):
    """The FAQ service the host builds when the booster flag is on."""
    service = _build_ticket_faq_service(
        pool=None, embedding_port=build_content_ops_faq_embedding_port()
    )
    if drafts is not None:
        service = TicketFAQMarkdownService(config=service.config, ticket_faqs=drafts)
    return service


async def _run(service, **kwargs):
    return await service.generate(
        scope=SCOPE,
        target_mode=TARGET_MODE,
        source_material=ROWS,
        max_items=0,
        **kwargs,
    )


async def _until(condition, what):
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.002)


def _adapter_warnings(caplog):
    return [
        record
        for record in caplog.records
        if record.name == ADAPTER_LOGGER and record.levelno == logging.WARNING
    ]


class _CountingExecutor(ThreadPoolExecutor):
    def __init__(self):
        super().__init__(max_workers=2)
        self.submitted = 0

    def submit(self, *args, **kwargs):
        self.submitted += 1
        return super().submit(*args, **kwargs)


# -- C1 (L1): the load and the encode are off the event loop ------------------


async def test_the_model_is_constructed_and_run_off_the_event_loop(package):
    loop_thread = threading.get_ident()

    result = await _run(_service())

    assert len(package.construct_threads) == 1
    assert len(package.encode_threads) == 1
    assert package.construct_threads[0] != loop_thread
    assert package.encode_threads[0] != loop_thread
    assert len(result.items) == 1


# -- C2 (L1): the loop serves others while the model loads --------------------


async def test_another_coroutine_finishes_while_the_model_is_still_loading(package):
    package.construct_gate.clear()
    run = asyncio.create_task(_run(_service()))
    await _until(package.construct_entered.is_set, "the load to start")

    async def other_request():
        await asyncio.sleep(0.01)
        return "served"

    assert await other_request() == "served"
    assert not run.done()

    package.construct_gate.set()
    result = await asyncio.wait_for(run, WAIT_SECONDS)
    assert len(result.items) == 1


# -- C3: no port builds in a worker thread too --------------------------------
# L2 ("a run with no port builds on the calling thread") was replaced by N1 of
# plans/PR-FAQ-Build-Off-Loop-Contract.md; tests/test_faq_build_off_loop.py
# covers it in full.


async def test_a_run_with_no_port_also_builds_in_a_worker_thread(package):
    executor = _CountingExecutor()
    asyncio.get_running_loop().set_default_executor(executor)

    without_port = await _run(TicketFAQMarkdownService())
    assert executor.submitted == 1

    await _run(_service())
    assert executor.submitted == 2

    assert without_port.items == ()
    assert package.construct_threads != []


# -- C4 (L3, L4): the run returns what the build returns ----------------------


async def test_the_run_returns_the_builds_result_cold_and_warm(package):
    service = _service()
    cold = await _run(service)
    warm = await _run(service)

    opportunities = source_rows_to_campaign_opportunities(
        ROWS, target_mode=TARGET_MODE, max_text_chars=service.config.max_text_chars
    ).opportunities
    direct = build_ticket_faq_markdown(
        opportunities,
        title=service.config.title,
        max_items=0,
        max_evidence_per_item=service.config.max_evidence_per_item,
        source_types=service.config.source_types,
        embedding_port=build_content_ops_faq_embedding_port(),
    )

    assert len(package.construct_threads) == 1
    assert cold == warm
    assert cold.markdown == direct.markdown
    assert cold.items == direct.items
    assert cold.output_checks == direct.output_checks
    assert len(cold.items) == 1
    assert cold.items[0]["source_ids"] == ("auto-1", "auto-2")


# -- C5 (L5, F1, I2): a model that cannot load --------------------------------


async def test_a_failed_load_is_logged_and_the_run_equals_a_run_with_no_port(
    package, caplog
):
    package.construct_fails_with = OSError("model is not in the local cache")
    caplog.set_level(logging.WARNING)

    with_port = await _run(_service())
    without_port = await _run(TicketFAQMarkdownService())

    assert with_port == without_port
    assert with_port.items == ()
    warnings = _adapter_warnings(caplog)
    assert len(warnings) == 1
    assert CONTENT_OPS_FAQ_EMBEDDING_MODEL in warnings[0].getMessage()
    assert "model is not in the local cache" in warnings[0].getMessage()


# -- C6 (L5, F3): a model that loads and then cannot encode -------------------


async def test_a_failed_encode_is_logged_and_the_run_equals_a_run_with_no_port(
    package, caplog
):
    package.encode_fails_with = RuntimeError("encode ran out of memory")
    caplog.set_level(logging.WARNING)

    with_port = await _run(_service())
    without_port = await _run(TicketFAQMarkdownService())

    assert len(package.construct_threads) == 1
    assert with_port == without_port
    warnings = _adapter_warnings(caplog)
    assert len(warnings) == 1
    assert CONTENT_OPS_FAQ_EMBEDDING_MODEL in warnings[0].getMessage()
    assert "encode ran out of memory" in warnings[0].getMessage()


async def test_a_working_model_logs_no_warning(package, caplog):
    caplog.set_level(logging.WARNING)

    await _run(_service())

    assert _adapter_warnings(caplog) == []


# -- C7 (L6): the next run loads again ----------------------------------------


async def test_the_run_after_a_failed_load_loads_again_and_merges(package):
    service = _service()
    package.construct_fails_with = OSError("model is not in the local cache")
    first = await _run(service)

    package.construct_fails_with = None
    second = await _run(service)

    assert first.items == ()
    assert len(package.construct_threads) == 2
    assert len(second.items) == 1
    assert second.items[0]["source_ids"] == ("auto-1", "auto-2")


# -- C8 (I4): one encode at a time --------------------------------------------


async def test_runs_at_once_encode_one_at_a_time(package):
    package.encode_seconds = 0.05
    service = _service()
    await _run(service)

    results = await asyncio.gather(*(_run(service) for _ in range(4)))

    assert package.encodes_finished == 5
    assert package.most_encodes_in_flight == 1
    assert all(len(result.items) == 1 for result in results)


# -- C9 (F5, I3): a cancelled run saves nothing -------------------------------


async def test_a_run_cancelled_during_the_encode_saves_no_draft(package):
    drafts = _DraftTable()
    service = _service(drafts=drafts)
    package.encode_gate.clear()
    run = asyncio.create_task(_run(service))
    await _until(package.encode_entered.is_set, "the encode to start")

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    package.encode_gate.set()
    await _until(lambda: package.encodes_finished == 1, "the thread to finish")
    await asyncio.sleep(0.05)

    assert drafts.saved == []

    later = await _run(service)
    assert len(drafts.saved) == 1
    assert later.saved_ids == ("faq-1",)
