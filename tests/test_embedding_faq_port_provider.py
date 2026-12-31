"""The Content Ops FAQ embedding port takes its service from the provider.

Contract: plans/PR-Embedding-FAQ-Port-Provider-Contract.md (P1 to P5, C1 to C7).

Only the third-party ``sentence_transformers`` package is replaced. The port,
the embedding service, the provider, the detector and the FAQ builder are the
real ones.
"""

import subprocess
import sys
import threading
import time
import types
from unittest.mock import patch

import numpy as np
import pytest

from atlas_brain._content_ops_infrastructure import (
    CONTENT_OPS_FAQ_EMBEDDING_DEVICE,
    CONTENT_OPS_FAQ_EMBEDDING_MODEL,
    CONTENT_OPS_FAQ_EMBEDDING_REVISION,
    build_content_ops_faq_embedding_port,
)
from atlas_brain.memory.quality import MemoryQualityDetector
from atlas_brain.services.embedding.sentence_transformer import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    get_embedding_service,
)
from extracted_content_pipeline.ticket_faq_markdown import build_ticket_faq_markdown

DIM = 8
WAIT_SECONDS = 20.0
FAQ_CONSTRUCTION = (
    CONTENT_OPS_FAQ_EMBEDDING_MODEL,
    {
        "device": CONTENT_OPS_FAQ_EMBEDDING_DEVICE,
        "local_files_only": True,
        "revision": CONTENT_OPS_FAQ_EMBEDDING_REVISION,
    },
)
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
        self.constructions: list[tuple[str, dict]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.fail_with: Exception | None = None


@pytest.fixture
def package():
    state = _Package()

    class _Model:
        """Stand-in for ``sentence_transformers.SentenceTransformer``.

        Text ``n`` of a batch gets a vector that leans a little further from
        the first axis, so neighbouring texts are close and input order shows.
        """

        device = "cpu"

        def __init__(self, model_name, **kwargs):
            state.constructions.append((model_name, kwargs))
            state.entered.set()
            assert state.gate.wait(WAIT_SECONDS)
            if state.fail_with is not None:
                raise state.fail_with

        def get_sentence_embedding_dimension(self):
            return DIM

        def encode(self, texts, **kwargs):
            if isinstance(texts, str):
                return self._vector(0)
            return np.stack([self._vector(n) for n in range(len(texts))])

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
        # Let a load that a test left blocked finish before the stand-in goes.
        state.gate.set()


def _faq_service():
    return get_embedding_service(
        CONTENT_OPS_FAQ_EMBEDDING_MODEL,
        device=CONTENT_OPS_FAQ_EMBEDDING_DEVICE,
        revision=CONTENT_OPS_FAQ_EMBEDDING_REVISION,
        local_files_only=True,
    )


# -- C1 (P1): the load policy is part of the identity -------------------------


def test_the_same_four_values_are_the_same_service():
    assert _faq_service() is _faq_service()


def test_a_request_that_differs_only_in_load_policy_is_another_service():
    online = get_embedding_service(
        CONTENT_OPS_FAQ_EMBEDDING_MODEL,
        device=CONTENT_OPS_FAQ_EMBEDDING_DEVICE,
        revision=CONTENT_OPS_FAQ_EMBEDDING_REVISION,
        local_files_only=False,
    )
    assert online is not _faq_service()
    assert online.local_files_only is False
    assert _faq_service().local_files_only is True


def test_an_unnamed_load_policy_means_the_load_may_fetch():
    unnamed = get_embedding_service(device="cpu")
    assert unnamed is get_embedding_service(device="cpu", local_files_only=False)
    assert unnamed is not get_embedding_service(device="cpu", local_files_only=True)
    assert unnamed.local_files_only is False


# -- C2, C3, C7 (P2, P3, I6): one offline service behind every port -----------


def test_two_ports_embed_through_one_offline_model(package):
    first = build_content_ops_faq_embedding_port()
    second = build_content_ops_faq_embedding_port()

    vectors = first.embed_texts(["refund help", "password reset"])
    second.embed_texts(["invoice copy"])

    assert package.constructions == [FAQ_CONSTRUCTION]
    assert len(vectors) == 2
    assert all(isinstance(row, tuple) and len(row) == DIM for row in vectors)
    assert all(isinstance(value, float) for row in vectors for value in row)
    assert vectors[0][1] == 0.0 and vectors[1][1] > 0.0


def test_the_service_behind_the_port_is_the_providers(package):
    port = build_content_ops_faq_embedding_port()
    assert not _faq_service().is_loaded

    port.embed_texts(["refund help", "password reset"])

    assert _faq_service().is_loaded


def test_building_the_port_loads_nothing(package):
    build_content_ops_faq_embedding_port()
    build_content_ops_faq_embedding_port()

    assert package.constructions == []
    assert not _faq_service().is_loaded


# -- C4 (concurrency): many threads, one construction -------------------------


def test_many_threads_building_and_embedding_construct_one_model(package):
    package.gate.clear()
    results: list = []
    errors: list = []

    def work():
        try:
            port = build_content_ops_faq_embedding_port()
            results.append(port.embed_texts(["refund help", "password reset"]))
        except Exception as exc:  # pragma: no cover - reported by the assert
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    assert package.entered.wait(WAIT_SECONDS)
    # Give the other threads time to reach the load the first one holds open.
    time.sleep(0.2)
    package.gate.set()
    for thread in threads:
        thread.join(WAIT_SECONDS)

    assert errors == []
    assert len(results) == 8
    assert package.constructions == [FAQ_CONSTRUCTION]


# -- C5 (P5, I1): the detector's service is not the FAQ port's ----------------


def test_the_detector_and_the_faq_port_each_load_their_own_model(package):
    MemoryQualityDetector().detect("s", "first turn starts the load")
    deadline = time.monotonic() + WAIT_SECONDS
    while not get_embedding_service(device="cpu").is_loaded:
        assert time.monotonic() < deadline, "timed out waiting for the detector's model"
        time.sleep(0.002)

    build_content_ops_faq_embedding_port().embed_texts(["refund help", "reset"])

    assert sorted(package.constructions, key=lambda item: item[0]) == sorted(
        [
            (
                DEFAULT_EMBEDDING_MODEL,
                {
                    "device": "cpu",
                    "local_files_only": False,
                    "revision": DEFAULT_EMBEDDING_REVISION,
                },
            ),
            FAQ_CONSTRUCTION,
        ],
        key=lambda item: item[0],
    )
    assert get_embedding_service(device="cpu") is not _faq_service()


# -- C6 (F1, I3): through the real FAQ builder --------------------------------


def test_a_model_that_is_not_on_disk_leaves_the_faq_as_if_there_were_no_port(package):
    package.fail_with = OSError("model is not in the local cache")
    port = build_content_ops_faq_embedding_port()

    with_port = build_ticket_faq_markdown(ROWS, max_items=0, embedding_port=port)
    without_port = build_ticket_faq_markdown(ROWS, max_items=0)

    assert package.constructions == [FAQ_CONSTRUCTION]
    assert with_port == without_port
    # Unmerged: both tickets stay single, so neither becomes a FAQ item.
    assert with_port.items == ()
    assert with_port.non_repeat_ticket_count == 2


def test_rows_the_model_places_close_together_are_merged(package):
    merges: list = []

    result = build_ticket_faq_markdown(
        ROWS,
        max_items=0,
        embedding_port=build_content_ops_faq_embedding_port(),
        embedding_merge_recorder=merges.append,
    )

    assert package.constructions == [FAQ_CONSTRUCTION]
    assert [(m["left_source_id"], m["right_source_id"]) for m in merges] == [
        ("auto-1", "auto-2")
    ]
    assert len(result.items) == 1
    assert result.items[0]["source_ids"] == ("auto-1", "auto-2")
    assert result.non_repeat_ticket_count == 0


# -- Settings import where numpy is not installed ------------------------------


def test_settings_and_the_provider_import_where_numpy_is_not_installed():
    """The extracted-pipeline CI job has no numpy and imports atlas_brain.config."""
    program = """
import sys

class _NoNumpy:
    def find_spec(self, name, path=None, target=None):
        if name == "numpy" or name.startswith("numpy."):
            raise ModuleNotFoundError("No module named 'numpy'")

sys.meta_path.insert(0, _NoNumpy())
import atlas_brain.config
from atlas_brain.services.embedding.sentence_transformer import get_embedding_service

get_embedding_service(device="cpu")
assert "numpy" not in sys.modules
print("imported")
"""
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "imported"
