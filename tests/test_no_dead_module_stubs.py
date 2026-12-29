"""Test files must not decide for the whole process whether a module is real or fake.

``tests/conftest.py`` decides once, before any test file is collected:

- it imports the real ``asyncpg``, MCP SDK (which brings its HTTP stack),
  ``numpy`` and ``dateparser``, so a ``sys.modules.setdefault(name, MagicMock())``
  for one of those names can never take effect and only misleads the reader.
  That includes ``mcp`` itself: a test of an MCP server runs against the SDK,
  and its ``TokenError`` and other classes come from the SDK, not a stand-in;
- it installs a MagicMock for every name in ``FAKED_FOR_THE_RUN``, so a second
  per-file stub is either a no-op or a silent override of the shared fake.

The other names are packages no code imports, and ``pytrends``, which one task
imports through importlib and which the tests that reach that import patch for
their own duration.

Entries made inside ``patch.dict(sys.modules, ...)`` are not covered: they are
undone when the block exits.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.conftest import FAKED_FOR_THE_RUN, REAL_PACKAGES

TESTS_DIR = Path(__file__).resolve().parent

# Loaded for real before collection (directly, or by the MCP SDK import).
ALWAYS_REAL = frozenset(
    {
        "asyncpg",
        "mcp",
        "httpx",
        "httpx_sse",
        "sse_starlette",
        "anyio",
        "uvicorn",
        "starlette",
        "pydantic_settings",
        "numpy",
        "dateparser",
    }
)
# A MagicMock for the whole run, installed by conftest.
FAKED = frozenset(name.split(".")[0] for name in FAKED_FOR_THE_RUN)
# Imported by no code outside tests.
UNUSED = frozenset({"accelerate", "bitsandbytes"})
# Imported by one task through importlib. A test that reaches that import
# patches it for its own duration; nothing needs it for the whole process.
PATCH_PER_TEST = frozenset({"pytrends"})
DEAD_STUB_PACKAGES = ALWAYS_REAL | FAKED | UNUSED | PATCH_PER_TEST
# Checked at run time: each must be the installed module, not a stand-in. The
# MCP names are the ones test files used to replace with their own stand-ins.
REAL_BEFORE_COLLECTION = (
    "asyncpg",
    "numpy",
    "dateparser",
    "httpx",
    "starlette",
    "mcp",
    "mcp.server",
    "mcp.server.fastmcp",
    "mcp.server.fastmcp.exceptions",
    "mcp.server.auth.provider",
    "mcp.server.auth.settings",
    "mcp.server.transport_security",
    "mcp.shared.auth",
)


def _is_sys_modules(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _names(node: ast.AST) -> list[str]:
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def stubbed_module_names(source: str) -> list[tuple[int, str]]:
    """Module names ``source`` writes into ``sys.modules`` and leaves there."""
    tree = ast.parse(source)
    # Every value ever bound to a name, in any scope. A loop over a name is
    # checked against all of them, so a later or shadowing assignment cannot
    # hide the list the loop really used.
    assigned: dict[str, list[ast.AST]] = {}
    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                assigned.setdefault(target.id, []).append(value)
    found: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and any(
            (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "setdefault" and _is_sys_modules(n.func.value))
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) and _is_sys_modules(t.value) for t in n.targets))
            for n in ast.walk(node)
        ):
            sources = assigned.get(node.iter.id, []) if isinstance(node.iter, ast.Name) else [node.iter]
            for source in sources:
                found.update((node.lineno, name) for name in _names(source))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setdefault"
            and _is_sys_modules(node.func.value)
            and node.args
        ):
            found.update((node.lineno, name) for name in _names(node.args[0]))
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and _is_sys_modules(target.value):
                    found.update((node.lineno, name) for name in _names(target.slice))
    return sorted(found)


def dead_stubs(source: str) -> list[tuple[int, str]]:
    return [(line, name) for line, name in stubbed_module_names(source) if name.split(".")[0] in DEAD_STUB_PACKAGES]


def test_no_test_file_stubs_a_dead_module_name():
    offenders = {}
    for path in sorted(TESTS_DIR.rglob("*.py")):
        if path == Path(__file__).resolve():
            continue
        found = dead_stubs(path.read_text(encoding="utf-8"))
        if path == TESTS_DIR / "conftest.py":
            # The one place that may install a fake, and only the listed names.
            found = [(line, name) for line, name in found if name not in FAKED_FOR_THE_RUN]
        if found:
            offenders[str(path.relative_to(TESTS_DIR))] = found
    assert offenders == {}


def test_conftest_decided_real_or_fake_before_this_file_was_imported():
    for name in FAKED_FOR_THE_RUN:
        assert isinstance(sys.modules.get(name), Mock) is not REAL_PACKAGES, name
    for name in REAL_BEFORE_COLLECTION:
        module = sys.modules.get(name)
        assert module is not None, name
        assert not isinstance(module, Mock), name
        assert getattr(module, "__file__", None), name


@pytest.mark.real_packages
def test_a_real_packages_test_runs_only_when_nothing_is_faked():
    # Skipped in an ordinary run. If the skip ever stopped applying, this would
    # run against the fakes and fail here.
    assert REAL_PACKAGES
    for name in FAKED_FOR_THE_RUN:
        assert not isinstance(sys.modules.get(name), Mock), name


def test_always_real_and_faked_do_not_overlap():
    assert ALWAYS_REAL & FAKED == frozenset()
    assert {"torch", "transformers", "cv2", "curl_cffi", "playwright", "nemo"} <= FAKED


def test_scan_reports_each_stub_shape():
    source = (
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "for name in ['not_listed', 'asyncpg', 'mcp.server.fastmcp']:\n"
        "    sys.modules.setdefault(name, MagicMock())\n"
        "_MODS = ('pytrends', 'numpy', 'nemo.collections.asr')\n"
        "for name in _MODS:\n"
        "    sys.modules[name] = MagicMock()\n"
        "sys.modules.setdefault('httpx', MagicMock())\n"
        "sys.modules['uvicorn'] = MagicMock()\n"
    )
    assert dead_stubs(source) == [
        (3, "asyncpg"),
        (3, "mcp.server.fastmcp"),
        (6, "nemo.collections.asr"),
        (6, "numpy"),
        (6, "pytrends"),
        (8, "httpx"),
        (9, "uvicorn"),
    ]


def test_scan_ignores_scoped_patches_other_packages_and_lookalikes():
    source = (
        "import sys\n"
        "from unittest.mock import MagicMock, patch\n"
        "for name in ['not_listed.sub', 'atlas_brain.api', 'asyncpg_helpers', 'httpx2', 'torchvision', 'mcp_helpers']:\n"
        "    sys.modules.setdefault(name, MagicMock())\n"
        "for name in ['asyncpg', 'httpx']:\n"
        "    print(name)\n"
        "def test_x():\n"
        "    with patch.dict(sys.modules, {'pytrends': MagicMock()}):\n"
        "        pass\n"
        "    with patch('httpx.AsyncClient'):\n"
        "        pass\n"
        "real = sys.modules.get('asyncpg')\n"
        "sys.modules.pop('asyncpg', None)\n"
    )
    assert dead_stubs(source) == []


def test_scan_checks_every_value_bound_to_a_looped_name():
    reassigned = (
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "_MODS = ('asyncpg',)\n"
        "for name in _MODS:\n"
        "    sys.modules.setdefault(name, MagicMock())\n"
        "_MODS = ('not_listed',)\n"
    )
    assert dead_stubs(reassigned) == [(4, "asyncpg")]
    shadowed = (
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "_MODS: tuple = ('httpx',)\n"
        "for name in _MODS:\n"
        "    sys.modules.setdefault(name, MagicMock())\n"
        "def helper():\n"
        "    _MODS = ('not_listed',)\n"
        "    return _MODS\n"
    )
    assert dead_stubs(shadowed) == [(4, "httpx")]
    extended = (
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "_MODS = ['not_listed']\n"
        "_MODS += ['pytrends.request']\n"
        "for name in _MODS:\n"
        "    sys.modules[name] = MagicMock()\n"
    )
    assert dead_stubs(extended) == [(5, "pytrends.request")]
