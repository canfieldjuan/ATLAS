"""
Pytest fixtures for Atlas Brain end-to-end testing.

Provides fixtures for:
- Database initialization and cleanup
- Orchestrator with mocked services
- Session and conversation management
"""

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

# Set test environment before importing atlas modules
os.environ.setdefault("ATLAS_DB_ENABLED", "true")
os.environ.setdefault("ATLAS_DB_HOST", "localhost")
os.environ.setdefault("ATLAS_DB_PORT", "5433")
os.environ.setdefault("ATLAS_DB_DATABASE", "atlas")
os.environ.setdefault("ATLAS_DB_USER", "atlas")
os.environ.setdefault("ATLAS_DB_PASSWORD", "atlas_dev_password")

# Tests must never inherit the developer's git configuration. A global
# core.hooksPath made the pre-push hook fire inside the throwaway repos tests
# build, and that hook re-ran this suite, which pushed again -- unbounded
# recursion that exhausted system memory. Assigned, not setdefault: hermetic
# git is a guarantee, not a default a stale environment can override.
os.environ["GIT_CONFIG_GLOBAL"] = os.devnull
os.environ["GIT_CONFIG_SYSTEM"] = os.devnull
# Closed source for env-delivered Git config controls. Exact names are the
# complete non-numbered set this slice handles; prefixes cover Git's numbered
# key/value pairs. Other GIT_CONFIG_* names stay unchanged unless a future proof
# shows Git treats them as config injection.
_GIT_CONFIG_INJECTION_ENV_NAMES = ("GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS")
_GIT_CONFIG_INJECTION_ENV_PREFIXES = ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
for name in list(os.environ):
    if (
        name in _GIT_CONFIG_INJECTION_ENV_NAMES
        or name.startswith(_GIT_CONFIG_INJECTION_ENV_PREFIXES)
    ):
        os.environ.pop(name, None)

# GIT_TEMPLATE_DIR is not config, but it can install a developer hook into every
# fixture repo created by plain git init. Clear it with the inherited config
# controls so throwaway repos cannot copy hook state before their first push.
os.environ.pop("GIT_TEMPLATE_DIR", None)

# Keep the recursion guard scripts/local_pr_review.sh exports into the unit
# gate. A test that pushes into a repo carrying a managed pre-push hook would
# otherwise re-enter review -> unit gate -> pytest and exhaust the machine, so
# the guard is preserved by default rather than dropped suite-wide. The handful
# of tests that assert the hook *runs* clear it per module (see
# tests/test_install_local_pr_hook.py and tests/test_push_pr_wrapper.py), which
# keeps every other test protected.
os.environ.setdefault("ATLAS_SKIP_LOCAL_PR_REVIEW", "1")

# Neutralizing global config also drops user.name/user.email. Most git fixtures
# set an identity locally, but not all of them do, so supply one via env -- it
# applies with no config file at all. setdefault so a fixture can still override.
os.environ.setdefault("GIT_AUTHOR_NAME", "Atlas Test")
os.environ.setdefault("GIT_AUTHOR_EMAIL", "test@example.invalid")
os.environ.setdefault("GIT_COMMITTER_NAME", "Atlas Test")
os.environ.setdefault("GIT_COMMITTER_EMAIL", "test@example.invalid")

# The unit backstop installs asyncpg, so load the real driver before test module
# collection. This prevents legacy import-time sys.modules.setdefault("asyncpg",
# MagicMock()) helpers from poisoning later DB-fixture tests.
try:
    import asyncpg  # noqa: F401
    import asyncpg.exceptions  # noqa: F401
except ModuleNotFoundError:
    pass

# Same discipline for the MCP SDK: every MCP test module imports the real
# package. Test files used to install a MagicMock "mcp.server.fastmcp" with
# sys.modules.setdefault; with the SDK loaded here first those were no-ops, and
# they are now removed and forbidden by tests/test_no_dead_module_stubs.py.
# The SDK is pinned in requirements.txt, which the unit gate installs.
try:
    import mcp.server.auth.provider  # noqa: F401
    import mcp.server.fastmcp  # noqa: F401
    import mcp.server.fastmcp.exceptions  # noqa: F401
except ModuleNotFoundError:
    pass

# numpy and dateparser are used for real by tests and by the code under test.
# Loading them here keeps that true for any selection of test files.
try:
    import dateparser  # noqa: F401
    import numpy  # noqa: F401
except ModuleNotFoundError:
    pass

# GPU, audio, browser and scraping packages that unit tests never run for real.
# Each name is a MagicMock for the whole run, whether or not the package is
# installed, so a test sees the same module alone, in a selected subset or in
# the full suite. Test files used to install these themselves with
# sys.modules.setdefault, which made the first file collected decide for every
# other file. A test that needs different behaviour from one of them patches it
# for its own duration with patch.dict(sys.modules, ...).
# tests/test_no_dead_module_stubs.py checks this list and forbids per-file stubs.
#
# A test that needs one of these packages for real (it loads a model, say)
# carries @pytest.mark.real_packages. Such tests are skipped unless the run sets
# ATLAS_TEST_REAL_PACKAGES=1, and with that set nothing below is faked. One
# switch, so a run is either all fakes or all real packages, never a mix that
# depends on which file was collected first.
REAL_PACKAGES_ENV = "ATLAS_TEST_REAL_PACKAGES"
REAL_PACKAGES = os.environ.get(REAL_PACKAGES_ENV) == "1"
FAKED_FOR_THE_RUN = (
    "torch",
    "torchaudio",
    "transformers",
    "sentence_transformers",
    "llama_cpp",
    "cv2",
    "sounddevice",
    "soundfile",
    "nemo.collections",
    "nemo.collections.asr",
    "nemo.collections.asr.models",
    "curl_cffi",
    "curl_cffi.requests",
    "playwright",
    "playwright.async_api",
    "playwright_stealth",
)
if not REAL_PACKAGES:
    for _name in FAKED_FOR_THE_RUN:
        sys.modules[_name] = MagicMock(name=_name)


_SELF_POOL_LIVE_FILES = {
    "test_b2b_challenger_claims_api_live.py",
    "test_b2b_vendor_claims_api_live.py",
    "test_evidence_claim_audit_live.py",
    "test_evidence_claim_builder_live.py",
    "test_evidence_claim_repository_live.py",
    "test_live_autonomous.py",
    "test_reasoning_live.py",
    "test_vendor_dashboard_claims_live.py",
}

_INTEGRATION_FIXTURE_NAMES = {"db_pool", "live_pool"}


def _markexpr_excludes_integration(config) -> bool:
    markexpr = getattr(config.option, "markexpr", "") or ""
    return "not integration" in " ".join(markexpr.lower().split())


def pytest_ignore_collect(collection_path, config):
    if _markexpr_excludes_integration(config):
        if Path(str(collection_path)).name in _SELF_POOL_LIVE_FILES:
            return True
    return None


def pytest_collection_modifyitems(session, config, items):
    integration = pytest.mark.integration
    needs_real_packages = pytest.mark.skip(
        reason=f"needs real packages; run with {REAL_PACKAGES_ENV}=1"
    )
    for item in items:
        if not REAL_PACKAGES and item.get_closest_marker("real_packages"):
            item.add_marker(needs_real_packages)
        if (
            _INTEGRATION_FIXTURE_NAMES.intersection(item.fixturenames)
            or Path(str(item.fspath)).name in _SELF_POOL_LIVE_FILES
        ):
            item.add_marker(integration)


@pytest.fixture(autouse=True)
def _restore_config_module_globals():
    """Undo importlib.reload(atlas_brain.config) after any test, suite-wide.

    Several test modules reload the config module to re-read an env var. A
    reload rebinds `settings` (and every class) to new objects: test modules
    that bound `from atlas_brain.config import settings` at import time keep
    the old object, while production code that imports lazily reads the new
    one, so a later test's monkeypatch on `settings` silently stops reaching
    the code under test. This lives here, not in the reloading modules, so
    every current and future reloader is covered by one enforcement point.
    """
    try:
        import atlas_brain.config as config_mod
    except ModuleNotFoundError:
        # Dependency-free jobs (e.g. the contact-write-boundary self-check)
        # run a few pure tests without the app's requirements installed.
        yield
        return

    before = dict(vars(config_mod))
    yield
    if config_mod.settings is not before["settings"]:
        for name, value in before.items():
            setattr(config_mod, name, value)


# Packages this repository owns. A test may drop one of their modules from
# sys.modules and import it again, or put a stand-in there, to exercise an
# import-time branch; it may not leave that in place for the next test.
OWN_PACKAGE_PREFIXES = (
    "atlas_brain",
    "atlas_comms",
    "atlas_edge",
    "extracted_",
    "scripts",
)


_NOT_BOUND = object()


def _package_binding(name: str) -> object:
    """What the parent package of module ``name`` has bound under its last part."""
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    return vars(parent).get(child, _NOT_BOUND) if parent is not None else _NOT_BOUND


def own_modules() -> dict:
    """The repository's own loaded modules: name -> (module, package binding)."""
    return {
        name: (module, _package_binding(name))
        for name, module in list(sys.modules.items())
        if name.startswith(OWN_PACKAGE_PREFIXES)
    }


def restore_own_modules(before: dict) -> list[str]:
    """Put back every module in ``before`` that was replaced or removed.

    Returns the names it restored. A module is two things to the import
    system: the ``sys.modules`` entry and the attribute on its parent package.
    Tests that reset a module change either or both (some drop the attribute
    as well as the entry), so both are put back to what the snapshot recorded.
    A binding the package had before under a submodule's name is kept whatever
    it was; a binding that was absent before is removed again only when it is
    the replacement module.

    Modules first imported after ``before`` was taken are left alone, with one
    exception: a submodule first imported while its package was replaced is
    dropped. The import system bound it as an attribute of the replacement,
    not of the package put back here, so leaving it would give a module that
    ``sys.modules`` has and its own package does not. The next import loads
    it against the real package. A package whose module object never changed
    (only its binding on its own parent was repaired) keeps its late imports:
    they are bound to that same package object.
    """
    restored = []
    for name, (module, _binding) in before.items():
        if sys.modules.get(name) is not module:
            sys.modules[name] = module
            restored.append(name)
    # Only these had another module object (or none) standing in for them.
    replaced = tuple(name + "." for name in restored)
    # Bindings second: every parent package is the original again by now.
    for name, (module, binding) in before.items():
        parent_name, _, child = name.rpartition(".")
        if not parent_name or parent_name not in before:
            continue
        namespace = vars(before[parent_name][0])
        current = namespace.get(child, _NOT_BOUND)
        if current is binding:
            continue
        if binding is not _NOT_BOUND:
            namespace[child] = binding
            if name not in restored:
                restored.append(name)
        elif getattr(current, "__name__", None) == name and current is not module:
            del namespace[child]
    if replaced:
        for name in list(sys.modules):
            if (
                name.startswith(OWN_PACKAGE_PREFIXES)
                and name not in before
                and name.startswith(replaced)
            ):
                del sys.modules[name]
    return restored


@pytest.fixture(autouse=True)
def _restore_own_modules():
    """Each test starts with the module objects the previous one started with.

    Several test files reload one of the repository's modules, or swap in a
    stand-in, and did not all put the original back. Test files that had bound
    ``from package import module`` at import time then held a different object
    from the one ``sys.modules`` served to code importing lazily, so a patch on
    one never reached the other and the outcome depended on test order. Like
    the config fixture above, this is one enforcement point for every current
    and future file. tests/test_own_modules_restored.py covers it.
    """
    before = own_modules()
    yield
    restore_own_modules(before)


@pytest.fixture(autouse=True)
def _fresh_embedding_services():
    """Start and end every test with no shared embedding service.

    The services are process-wide. Without this, a model one test loaded,
    often a stand-in, would be the loaded model of the next test.
    """
    def reset():
        module = sys.modules.get("atlas_brain.services.embedding.sentence_transformer")
        if module is not None:
            module.reset_embedding_services()

    reset()
    yield
    reset()


@pytest.fixture(autouse=True)
def _disable_leads_ntfy_topic(monkeypatch):
    """Repo-wide safety: keep the new-lead push OFF in EVERY test, regardless of
    the checkout's .env, so no route-level test in any module can publish fake
    lead PII to the live ntfy topic (the public intake route wires the production
    notifier). Tests that exercise the transport re-enable it explicitly, and
    their own monkeypatch — applied after this autouse — wins.
    (Codex #2332 R2/R12: the per-file disable fixture did not cover route tests
    such as test_eom_lead_pipeline_integration.py / test_eom_sent_email_tenant_scope.py.)
    """
    try:
        from atlas_brain.config import settings
    except Exception:
        return
    alerts = getattr(settings, "alerts", None)
    if alerts is not None and hasattr(alerts, "leads_ntfy_topic"):
        monkeypatch.setattr(alerts, "leads_ntfy_topic", "", raising=False)


@pytest.fixture(scope="session")
def event_loop():
    """Create event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="function")
async def db_pool():
    """
    Initialize database pool for testing.

    Yields the pool and cleans up after tests.
    """
    from atlas_brain.storage.database import get_db_pool, DatabasePool

    # Reset global pool to ensure fresh state
    import atlas_brain.storage.database as db_module
    db_module._db_pool = None

    pool = get_db_pool()
    await pool.initialize()

    yield pool

    await pool.close()
    db_module._db_pool = None


@pytest_asyncio.fixture
async def test_session(db_pool) -> UUID:
    """
    Create a test session in the database.

    Creates a new session for testing and cleans up after.
    """
    from atlas_brain.storage.repositories.session import get_session_repo
    import atlas_brain.storage.repositories.session as session_module

    # Reset global repo
    session_module._session_repo = None

    repo = get_session_repo()
    session = await repo.create_session(
        user_id=None,  # Anonymous session for tests
        terminal_id="test-terminal",
    )

    yield session.id

    # Cleanup: close and delete session
    try:
        await repo.close_session(session.id)
    except Exception:
        pass


async def create_test_user(db_pool, name: str = "Test User") -> UUID:
    """Helper to create a test user in the database."""
    user_id = uuid4()
    await db_pool.execute(
        """
        INSERT INTO users (id, name, created_at)
        VALUES ($1, $2, NOW())
        ON CONFLICT (id) DO NOTHING
        """,
        user_id,
        name,
    )
    return user_id


@pytest_asyncio.fixture
async def test_user_session(db_pool) -> tuple[UUID, UUID]:
    """
    Create a test session with a user ID.

    Returns (session_id, user_id) tuple.
    """
    from atlas_brain.storage.repositories.session import get_session_repo
    import atlas_brain.storage.repositories.session as session_module

    session_module._session_repo = None
    repo = get_session_repo()

    # Create user first (required for foreign key)
    user_id = await create_test_user(db_pool, "Test User")

    session = await repo.create_session(
        user_id=user_id,
        terminal_id="test-terminal",
    )

    yield session.id, user_id

    # Cleanup
    try:
        await repo.close_session(session.id)
        await db_pool.execute("DELETE FROM users WHERE id = $1", user_id)
    except Exception:
        pass


@pytest_asyncio.fixture
async def conversation_repo(db_pool):
    """Get conversation repository with fresh state."""
    from atlas_brain.storage.repositories.conversation import get_conversation_repo
    import atlas_brain.storage.repositories.conversation as conv_module

    conv_module._conversation_repo = None
    return get_conversation_repo()


@pytest_asyncio.fixture
async def session_repo(db_pool):
    """Get session repository with fresh state."""
    from atlas_brain.storage.repositories.session import get_session_repo
    import atlas_brain.storage.repositories.session as session_module

    session_module._session_repo = None
    return get_session_repo()
