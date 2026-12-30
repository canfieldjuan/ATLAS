"""The default embedding model loads at one pinned revision (R1-R5).

Contract: plans/PR-Embedding-Model-Revision-Contract.md.

The unit tests replace only the third-party ``sentence_transformers`` package
with a stand-in that records what it was asked to load. Everything on the
Atlas side is real: the embedding service, the intent router and its settings.
The ``real_packages`` tests load the real model.
"""

import itertools
import logging
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from atlas_brain.config import IntentRouterConfig
from atlas_brain.services.embedding.sentence_transformer import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    SentenceTransformerEmbedding,
    get_embedding_service,
)
from atlas_brain.services.intent_router import SemanticIntentRouter

OTHER_MODEL = "example/other-model"
OTHER_REVISION = "0123456789abcdef0123456789abcdef01234567"
UNKNOWN_REVISION = "0" * 40
REPO_ROOT = Path(__file__).resolve().parents[1]


class _RecordingModel:
    """Stand-in for ``sentence_transformers.SentenceTransformer``."""

    device = "cpu"
    requests: list = []

    def __init__(self, model_name, **kwargs):
        type(self).requests.append((model_name, kwargs))

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return np.ones(4, dtype=np.float32)
        return np.ones((len(texts), 4), dtype=np.float32)


@pytest.fixture
def requests():
    """What the third-party package was asked to load, in order."""
    package = types.ModuleType("sentence_transformers")
    package.SentenceTransformer = _RecordingModel
    _RecordingModel.requests = []
    with patch.dict(sys.modules, {"sentence_transformers": package}):
        yield _RecordingModel.requests


def _router(**settings):
    router = SemanticIntentRouter()
    router._config = IntentRouterConfig(_env_file=None, **settings)
    return router


# -- C1 (R1): one statement of identity --------------------------------------


def test_the_revision_is_written_in_one_python_file():
    holders = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "atlas_brain").rglob("*.py")
        if DEFAULT_EMBEDDING_REVISION in path.read_text(encoding="utf-8")
    )
    assert holders == ["atlas_brain/services/embedding/sentence_transformer.py"]


def test_the_router_setting_defaults_to_the_one_model_constant():
    config = IntentRouterConfig(_env_file=None)
    assert config.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert config.embedding_revision is None


def test_the_pin_is_a_full_commit_id():
    # The pin must pass the same rule the setting enforces.
    assert (
        IntentRouterConfig(
            _env_file=None, embedding_revision=DEFAULT_EMBEDDING_REVISION
        ).embedding_revision
        == DEFAULT_EMBEDDING_REVISION
    )


# -- C2 (R2): the default model always loads at the pin ----------------------


def test_a_default_service_loads_the_pinned_revision(requests):
    SentenceTransformerEmbedding().load()
    assert [(name, kw["revision"]) for name, kw in requests] == [
        (DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION)
    ]


def test_the_shared_service_is_the_default_model_at_the_pin():
    service = get_embedding_service()
    assert (service.model_name, service.revision) == (
        DEFAULT_EMBEDDING_MODEL,
        DEFAULT_EMBEDDING_REVISION,
    )


@pytest.mark.parametrize("load", ["sync", "async"])
async def test_the_router_loads_the_pinned_revision_by_default(requests, load, caplog):
    router = _router()
    with caplog.at_level(logging.WARNING, logger="atlas.services.intent_router"):
        if load == "sync":
            router.load_sync()
        else:
            await router.load()
    assert [(name, kw["revision"]) for name, kw in requests] == [
        (DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION)
    ]
    assert "no pinned revision" not in caplog.text


# -- C4 (R3, I1): a given revision is never replaced -------------------------


@pytest.mark.parametrize("model", [DEFAULT_EMBEDDING_MODEL, OTHER_MODEL])
def test_a_caller_given_revision_reaches_the_package_unchanged(requests, model):
    SentenceTransformerEmbedding(model_name=model, revision=OTHER_REVISION).load()
    assert [(name, kw["revision"]) for name, kw in requests] == [(model, OTHER_REVISION)]


@pytest.mark.parametrize("model", [DEFAULT_EMBEDDING_MODEL, OTHER_MODEL])
def test_the_setting_revision_reaches_the_package_unchanged(requests, model, caplog):
    router = _router(embedding_model=model, embedding_revision=OTHER_REVISION)
    with caplog.at_level(logging.WARNING, logger="atlas.services.intent_router"):
        router.load_sync()
    assert [(name, kw["revision"]) for name, kw in requests] == [(model, OTHER_REVISION)]
    assert "no pinned revision" not in caplog.text


# -- C5 (R4, I2): another model with no revision still loads, with a warning --


def test_another_model_with_no_revision_is_requested_by_name_only(requests):
    service = SentenceTransformerEmbedding(model_name=OTHER_MODEL)
    service.load()
    assert service.revision is None
    assert [(name, "revision" in kw) for name, kw in requests] == [(OTHER_MODEL, False)]


def test_the_router_warns_once_for_another_model_with_no_revision(requests, caplog):
    router = _router(embedding_model=OTHER_MODEL)
    with caplog.at_level(logging.WARNING, logger="atlas.services.intent_router"):
        router.load_sync()
    assert [(name, "revision" in kw) for name, kw in requests] == [(OTHER_MODEL, False)]
    warnings = [r for r in caplog.records if "no pinned revision" in r.getMessage()]
    assert len(warnings) == 1
    assert OTHER_MODEL in warnings[0].getMessage()


# -- R5: the revision is in the load log line --------------------------------


@pytest.mark.parametrize(
    "model, logged",
    [(DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION), (OTHER_MODEL, "unpinned")],
)
def test_the_load_log_line_names_the_revision(requests, caplog, model, logged):
    with caplog.at_level(logging.INFO, logger="atlas.services.embedding"):
        SentenceTransformerEmbedding(model_name=model).load()
    lines = [r.getMessage() for r in caplog.records if "Loading embedding model" in r.getMessage()]
    assert lines == ["Loading embedding model: %s (revision=%s)" % (model, logged)]


# -- C6 (F3): the setting accepts only a full commit id ----------------------


def test_the_setting_accepts_a_full_commit_id():
    config = IntentRouterConfig(_env_file=None, embedding_revision=OTHER_REVISION)
    assert config.embedding_revision == OTHER_REVISION


@pytest.mark.parametrize(
    "value",
    [
        "main",
        "v2.0",
        OTHER_REVISION[:7],
        OTHER_REVISION[:39],
        OTHER_REVISION + "0",
        OTHER_REVISION.upper(),
        OTHER_REVISION[:39] + "g",
        "",
        " " + OTHER_REVISION,
        OTHER_REVISION + "\n",
    ],
)
def test_the_setting_rejects_anything_else(value):
    with pytest.raises(ValidationError):
        IntentRouterConfig(_env_file=None, embedding_revision=value)


# The whole input grammar for the atlas_brain.config revision setting, not a
# list of examples: every character family, at every length around 40, inside
# every wrapper. The oracle is the contract's rule (F3) restated with no
# regular expression, so it cannot share a mistake with the validator.
_CHARACTER_FAMILIES = {
    "lowercase hex": "0123456789abcdef",
    "digits only": "0123456789",
    "letters a-f only": "abcdef",
    "uppercase hex": "0123456789ABCDEF",
    "mixed case hex": "0123456789abcDEF",
    "letters past f": "ghijklmnopqrstuv",
    "hex and punctuation": "0123456789abcde-",
    "hex and space": "0123456789abcde ",
}
_LENGTHS = (0, 1, 7, 39, 40, 41, 64, 80)
_WRAPPERS = {
    "bare": lambda body: body,
    "leading space": lambda body: " " + body,
    "trailing space": lambda body: body + " ",
    "trailing newline": lambda body: body + "\n",
    "trailing carriage return and newline": lambda body: body + "\r\n",
    "leading newline": lambda body: "\n" + body,
    "quoted": lambda body: '"' + body + '"',
    "scheme prefix": lambda body: "sha1:" + body,
}


def _spec_derived_expected(value):
    """F3: exactly 40 characters, each one of 0-9 or a-f."""
    return len(value) == 40 and all(ch in "0123456789abcdef" for ch in value)


def _body(family, length):
    alphabet = _CHARACTER_FAMILIES[family]
    return "".join(alphabet[i % len(alphabet)] for i in range(length))


def test_the_setting_admits_exactly_the_full_commit_ids_in_the_grammar():
    admitted, wrong = 0, []
    for family, length, wrapper in itertools.product(
        _CHARACTER_FAMILIES, _LENGTHS, _WRAPPERS
    ):
        value = _WRAPPERS[wrapper](_body(family, length))
        expected = _spec_derived_expected(value)
        try:
            IntentRouterConfig(_env_file=None, embedding_revision=value)
            actual = True
        except ValidationError:
            actual = False
        admitted += actual
        if actual != expected:
            wrong.append((family, length, wrapper, expected, actual))
    assert wrong == []
    # Three families are made only of 0-9 and a-f; each is admitted once, bare
    # and at length 40. Nothing else in the grammar is.
    assert admitted == 3


def test_the_setting_is_read_from_its_environment_variable(monkeypatch):
    monkeypatch.setenv("ATLAS_INTENT_ROUTER_EMBEDDING_REVISION", OTHER_REVISION)
    assert IntentRouterConfig(_env_file=None).embedding_revision == OTHER_REVISION
    monkeypatch.setenv("ATLAS_INTENT_ROUTER_EMBEDDING_REVISION", "main")
    with pytest.raises(ValidationError):
        IntentRouterConfig(_env_file=None)


# -- C3 (R2, real model) ------------------------------------------------------


@pytest.mark.real_packages
class TestPinnedRevisionRealModel:
    def test_the_default_model_loads_and_embeds_at_the_pin(self):
        service = SentenceTransformerEmbedding(device="cpu")
        assert service.revision == DEFAULT_EMBEDDING_REVISION
        service.load()
        try:
            assert service.embed("turn on the kitchen lights").shape == (384,)
        finally:
            service.unload()

    def test_an_unknown_revision_fails_to_load(self):
        # Proves the revision reaches the hub client and is not ignored: the
        # same model loads above and fails here.
        service = SentenceTransformerEmbedding(device="cpu", revision=UNKNOWN_REVISION)
        with pytest.raises(Exception):
            service.load()
        assert not service.is_loaded
