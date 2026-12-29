"""A test may replace one of the repository's own modules; the next test must not see it.

``tests/conftest.py`` restores them after every test (``_restore_own_modules``).
These tests exercise that restore step directly on a stand-in package, and
check the fixture is wired in by replacing a module in one test and reading
it back in the next.
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

from tests.conftest import OWN_PACKAGE_PREFIXES, own_modules, restore_own_modules

PACKAGE = "extracted_probe_pkg"
CHILD = PACKAGE + ".child"


@pytest.fixture
def probe_package():
    """A stand-in package under an owned prefix, removed again afterwards."""
    package = types.ModuleType(PACKAGE)
    package.__path__ = []
    child = types.ModuleType(CHILD)
    package.child = child
    sys.modules[PACKAGE] = package
    sys.modules[CHILD] = child
    try:
        yield package, child
    finally:
        sys.modules.pop(PACKAGE, None)
        sys.modules.pop(CHILD, None)


def test_probe_package_is_under_an_owned_prefix():
    assert PACKAGE.startswith(OWN_PACKAGE_PREFIXES)
    assert not "json".startswith(OWN_PACKAGE_PREFIXES)


def test_replaced_module_and_parent_attribute_are_restored(probe_package):
    package, child = probe_package
    before = own_modules()
    replacement = types.ModuleType(CHILD)
    sys.modules[CHILD] = replacement
    package.child = replacement

    assert restore_own_modules(before) == [CHILD]

    assert sys.modules[CHILD] is child
    assert package.child is child


def test_removed_module_is_restored(probe_package):
    package, child = probe_package
    before = own_modules()
    del sys.modules[CHILD]

    assert restore_own_modules(before) == [CHILD]

    assert sys.modules[CHILD] is child
    assert package.child is child


def test_untouched_modules_are_not_reported(probe_package):
    before = own_modules()

    assert restore_own_modules(before) == []


def test_dropped_parent_attribute_is_restored_with_the_module(probe_package):
    """Some test files pop the entry and delete the attribute as well."""
    package, child = probe_package
    before = own_modules()
    del sys.modules[CHILD]
    del package.child

    assert restore_own_modules(before) == [CHILD]

    assert sys.modules[CHILD] is child
    assert package.child is child


def test_dropped_parent_attribute_alone_is_restored(probe_package):
    package, child = probe_package
    before = own_modules()
    del package.child

    assert restore_own_modules(before) == [CHILD]

    assert package.child is child


def test_binding_the_package_had_before_is_kept(probe_package):
    """A package may bind another object under a submodule's name."""
    package, child = probe_package
    deliberate = object()
    package.child = deliberate
    before = own_modules()
    sys.modules[CHILD] = types.ModuleType(CHILD)
    package.child = sys.modules[CHILD]

    restore_own_modules(before)

    assert sys.modules[CHILD] is child
    assert package.child is deliberate


def test_binding_absent_before_is_removed_when_it_is_the_replacement(probe_package):
    package, child = probe_package
    del package.child
    before = own_modules()
    replacement = types.ModuleType(CHILD)
    sys.modules[CHILD] = replacement
    package.child = replacement

    restore_own_modules(before)

    assert sys.modules[CHILD] is child
    assert "child" not in vars(package)


def test_module_first_imported_after_the_snapshot_is_left_alone(probe_package):
    before = own_modules()
    late = types.ModuleType(PACKAGE + ".late")
    sys.modules[PACKAGE + ".late"] = late
    try:
        assert restore_own_modules(before) == []
        assert sys.modules[PACKAGE + ".late"] is late
    finally:
        del sys.modules[PACKAGE + ".late"]


def test_submodule_first_imported_under_a_replaced_package_is_dropped(probe_package):
    package, _child = probe_package
    before = own_modules()
    replacement = types.ModuleType(PACKAGE)
    replacement.__path__ = []
    sys.modules[PACKAGE] = replacement
    late = types.ModuleType(PACKAGE + ".late")
    sys.modules[PACKAGE + ".late"] = late
    replacement.late = late

    assert restore_own_modules(before) == [PACKAGE]

    assert sys.modules[PACKAGE] is package
    assert PACKAGE + ".late" not in sys.modules
    assert not hasattr(package, "late")


def test_late_import_is_kept_when_only_the_package_binding_was_repaired(
    tmp_path, monkeypatch
):
    """Real imports: the package object survives, so its late import must too."""
    top = "extracted_probe_real"
    package_dir = tmp_path / top / "pkg"
    package_dir.mkdir(parents=True)
    (tmp_path / top / "__init__.py").write_text("")
    (package_dir / "__init__.py").write_text("")
    (package_dir / "late.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        top_module = importlib.import_module(top)
        package = importlib.import_module(top + ".pkg")
        before = own_modules()
        del top_module.pkg
        late = importlib.import_module(top + ".pkg.late")

        assert restore_own_modules(before) == [top + ".pkg"]

        assert top_module.pkg is package
        assert sys.modules[top + ".pkg.late"] is late
        assert importlib.import_module(top + ".pkg.late") is late
        assert package.late is late
    finally:
        for name in [n for n in sys.modules if n == top or n.startswith(top + ".")]:
            del sys.modules[name]


def test_modules_outside_the_owned_prefixes_are_not_tracked():
    assert "json" not in own_modules()
    assert "pytest" not in own_modules()


# The two tests below run in file order. The first replaces a real module the
# way the reloading test files do; the second passes only if the autouse
# fixture put the original back in between.
_REAL_MODULE = "atlas_brain.utils"
# Loaded here, at collection, so the fixture's snapshot for step 1 holds it.
# A module a test both imports for the first time and replaces is not in the
# snapshot, and is left as the test left it.
_seen: dict[str, object] = {"original": importlib.import_module(_REAL_MODULE)}


def test_fixture_wiring_step_1_replace_a_real_module():
    original = _seen["original"]
    assert sys.modules[_REAL_MODULE] is original
    sys.modules.pop(_REAL_MODULE)
    reloaded = importlib.import_module(_REAL_MODULE)
    assert reloaded is not original
    assert sys.modules[_REAL_MODULE] is reloaded


def test_fixture_wiring_step_2_original_is_back():
    import atlas_brain

    assert sys.modules[_REAL_MODULE] is _seen["original"]
    assert atlas_brain.utils is _seen["original"]
