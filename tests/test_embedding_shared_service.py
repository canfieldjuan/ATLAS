"""One shared embedding service per identity, and repetition detection on it.

Contract: plans/PR-Embedding-Shared-Service-Contract.md (S1 to S6, C1 to C6).

Only the third-party ``sentence_transformers`` package is replaced. The
service, the provider, the intent router and the detector are the real ones.
The real model is covered in tests/test_memory_quality.py (C7).
"""

import logging
import sys
import threading
import time
import types
import zlib
from unittest.mock import patch

import numpy as np
import pytest

from atlas_brain.config import IntentRouterConfig
from atlas_brain.memory.quality import LOAD_RETRY_SECONDS, MemoryQualityDetector
from atlas_brain.services.embedding.sentence_transformer import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    get_embedding_service,
)
from atlas_brain.services.intent_router import SemanticIntentRouter

OTHER_MODEL = "example/other-model"
OTHER_REVISION = "0123456789abcdef0123456789abcdef01234567"
DIM = 256
WAIT_SECONDS = 20.0


class _Package:
    """What the stand-in package was asked to do, and switches to steer it."""

    def __init__(self):
        self.constructions: list[tuple[str, dict, int]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.fail_with: Exception | None = None
        self.fail_encode_once = False


def _model_class(package: _Package):
    class _Model:
        """Stand-in for ``sentence_transformers.SentenceTransformer``."""

        device = "cpu"

        def __init__(self, model_name, **kwargs):
            package.constructions.append((model_name, kwargs, threading.get_ident()))
            package.entered.set()
            assert package.gate.wait(WAIT_SECONDS)
            if package.fail_with is not None:
                raise package.fail_with

        def get_sentence_embedding_dimension(self):
            return DIM

        def encode(self, texts, **kwargs):
            if package.fail_encode_once:
                package.fail_encode_once = False
                raise RuntimeError("encode failed")
            if isinstance(texts, str):
                return _vector(texts)
            return np.stack([_vector(text) for text in texts])

    return _Model


def _vector(text: str) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().split():
        vector[zlib.crc32(word.encode("utf-8")) % DIM] += 1.0
    return vector / (float(np.linalg.norm(vector)) or 1.0)


@pytest.fixture
def package():
    state = _Package()
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _model_class(state)
    with patch.dict(sys.modules, {"sentence_transformers": module}):
        yield state
        # Let a load that a test left blocked finish before the stand-in goes.
        state.gate.set()


def _wait_until(condition, what: str) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.002)


def _detector_service():
    return get_embedding_service(device="cpu")


def _wait_loaded() -> None:
    _wait_until(lambda: _detector_service().is_loaded, "the embedding model to load")


def _router(**settings) -> SemanticIntentRouter:
    router = SemanticIntentRouter()
    router._config = IntentRouterConfig(_env_file=None, **settings)
    return router


def _records(caplog, text: str) -> list:
    return [r for r in caplog.records if text in r.getMessage()]


# -- C1 (S1): one service per identity ---------------------------------------


def test_the_same_identity_is_the_same_service():
    assert get_embedding_service(device="cpu") is get_embedding_service(device="cpu")
    assert get_embedding_service(device="cpu") is get_embedding_service(
        DEFAULT_EMBEDDING_MODEL, device="cpu", revision=DEFAULT_EMBEDDING_REVISION
    )


@pytest.mark.parametrize(
    "other",
    [
        {"model_name": OTHER_MODEL, "device": "cpu"},
        {"device": "cpu", "revision": OTHER_REVISION},
        {"device": "cuda"},
    ],
    ids=["model", "revision", "device"],
)
def test_a_different_identity_is_a_different_service(other):
    assert get_embedding_service(**other) is not get_embedding_service(device="cpu")
    assert get_embedding_service(**other) is get_embedding_service(**other)


@pytest.mark.parametrize("device", [None, ""])
def test_the_device_is_never_left_to_the_package(device):
    with pytest.raises(ValueError, match="device must be named"):
        get_embedding_service(device=device)


def test_the_default_device_is_the_cpu():
    assert get_embedding_service().device == "cpu"


# -- C2, C6 (S2, I4, I5): the router and the detector share ------------------


def test_default_settings_hold_one_copy_of_the_model(package):
    router = _router()
    router.load_sync()
    detector = MemoryQualityDetector()

    detector.detect("s", "what is on my calendar today", turn_id="t1")
    repeat = detector.detect("s", "what is on my calendar today", turn_id="t2")

    assert repeat.repetition is True and repeat.repetition_of_turn_id == "t1"
    assert router.get_embedder() is _detector_service()
    assert [(name, kw["revision"], kw["device"]) for name, kw, _ in package.constructions] == [
        (DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION, "cpu")
    ]


def test_a_router_on_another_model_leaves_the_detector_on_the_default(package):
    router = _router(embedding_model=OTHER_MODEL, embedding_revision=OTHER_REVISION)
    router.load_sync()
    detector = MemoryQualityDetector()

    detector.detect("s", "first turn starts the load")
    _wait_loaded()

    assert router.get_embedder() is not _detector_service()
    assert [(name, kw["revision"], kw["device"]) for name, kw, _ in package.constructions] == [
        (OTHER_MODEL, OTHER_REVISION, "cpu"),
        (DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION, "cpu"),
    ]


def test_unloading_the_router_keeps_the_shared_service(package):
    router = _router()
    router.load_sync()
    service = router.get_embedder()

    router.unload()

    assert router.get_embedder() is None and not router.is_loaded
    assert service.is_loaded and _detector_service() is service


# -- C3 (S3): no router needed -----------------------------------------------


def test_repeats_are_detected_with_no_router(package, caplog):
    detector = MemoryQualityDetector()
    with caplog.at_level(logging.INFO, logger="atlas.memory.quality"):
        detector.detect("s", "first turn starts the load")
        _wait_loaded()
        detector.detect("s", "remind me to call the dentist", turn_id="t1")
        repeat = detector.detect("s", "remind me to call the dentist", turn_id="t2")
        other = detector.detect("s", "play some jazz in the kitchen", turn_id="t3")

    assert repeat.repetition is True and repeat.repetition_of_turn_id == "t1"
    assert other.repetition is False
    # S6: said once, however many turns follow.
    assert len(_records(caplog, "Repetition detection available")) == 1


# -- C4 (S4, I1): the load is off the calling thread -------------------------


def test_the_first_turn_returns_while_the_model_loads(package):
    package.gate.clear()
    detector = MemoryQualityDetector()

    first = detector.detect("s", "is the garage door open", turn_id="t1")
    assert package.entered.wait(WAIT_SECONDS)
    second = detector.detect("s", "is the garage door open", turn_id="t2")

    # Both returned while the model was still being constructed.
    assert not _detector_service().is_loaded
    assert first.repetition is False and second.repetition is False
    assert len(package.constructions) == 1
    assert package.constructions[0][2] != threading.get_ident()

    package.gate.set()
    _wait_loaded()
    # Turns stored during the load were not cached, so this is not a repeat
    # of them; the one after it is a repeat of this one.
    third = detector.detect("s", "is the garage door open", turn_id="t3")
    fourth = detector.detect("s", "is the garage door open", turn_id="t4")
    assert third.repetition is False
    assert fourth.repetition is True and fourth.repetition_of_turn_id == "t3"
    assert len(package.constructions) == 1


def test_the_router_and_the_detector_share_one_load(package):
    package.gate.clear()
    detector = MemoryQualityDetector()
    detector.detect("s", "first turn starts the load")
    assert package.entered.wait(WAIT_SECONDS)

    router = _router()
    router_load = threading.Thread(target=router.load_sync, daemon=True)
    router_load.start()
    # The router is now waiting for the load the detector started.
    time.sleep(0.05)
    assert router_load.is_alive() and len(package.constructions) == 1

    package.gate.set()
    router_load.join(WAIT_SECONDS)
    assert not router_load.is_alive() and router.is_loaded
    assert len(package.constructions) == 1
    assert router.get_embedder() is _detector_service()


# -- C5 (S6, F1, I2): a failed load is reported and retried later ------------


def test_a_failed_load_warns_once_and_retries_after_the_wait(package, caplog):
    now = [1000.0]
    detector = MemoryQualityDetector(clock=lambda: now[0])
    package.fail_with = OSError("model hub unreachable")

    with caplog.at_level(logging.INFO, logger="atlas.memory.quality"):
        detector.detect("s", "first turn starts the load")
        _wait_until(lambda: _records(caplog, "failed to load"), "the load failure")
        _wait_until(lambda: not detector._loading, "the load thread to finish")

        # Inside the wait: no new attempt, and correction detection still works.
        now[0] += LOAD_RETRY_SECONDS - 1
        during = detector.detect("s", "no, I meant the other one")
        assert during.correction is True and during.repetition is False
        assert len(package.constructions) == 1

        # After the wait: one new attempt, which succeeds.
        package.fail_with = None
        now[0] += 1
        detector.detect("s", "this turn starts the second attempt")
        _wait_loaded()
        detector.detect("s", "what is the wifi password", turn_id="t1")
        repeat = detector.detect("s", "what is the wifi password", turn_id="t2")

    assert len(package.constructions) == 2
    assert repeat.repetition is True and repeat.repetition_of_turn_id == "t1"
    warnings = _records(caplog, "failed to load")
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
    assert "model hub unreachable" in warnings[0].getMessage()


def test_a_persistent_failure_costs_one_attempt_per_wait(package, caplog):
    now = [0.0]
    detector = MemoryQualityDetector(clock=lambda: now[0])
    package.fail_with = OSError("model hub unreachable")

    with caplog.at_level(logging.WARNING, logger="atlas.memory.quality"):
        for attempt in (1, 2, 3):
            for _ in range(5):
                detector.detect("s", "another turn")
            _wait_until(lambda: len(_records(caplog, "failed to load")) == attempt, "a failure")
            _wait_until(lambda: not detector._loading, "the load thread to finish")
            for _ in range(5):
                detector.detect("s", "another turn")
            assert len(package.constructions) == attempt
            now[0] += LOAD_RETRY_SECONDS

    assert len(_records(caplog, "failed to load")) == 3


# -- F2: one turn that cannot be embedded ------------------------------------


def test_a_turn_that_fails_to_embed_is_skipped_and_the_next_is_normal(package):
    detector = MemoryQualityDetector()
    detector.detect("s", "first turn starts the load")
    _wait_loaded()

    package.fail_encode_once = True
    failed = detector.detect("s", "lock the front door", turn_id="t1")
    after = detector.detect("s", "lock the front door", turn_id="t2")
    repeat = detector.detect("s", "lock the front door", turn_id="t3")

    assert failed.repetition is False
    # t1 was not cached, so t2 is the first of its kind and t3 repeats t2.
    assert after.repetition is False
    assert repeat.repetition is True and repeat.repetition_of_turn_id == "t2"
