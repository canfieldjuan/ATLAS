"""No test file may plant a fake ``PIL`` in ``sys.modules``.

Pillow is a pinned runtime requirement and is installed wherever the suite
runs. A mock left under ``PIL`` stays for the whole pytest process, so a
library that reads a real attribute from it on import (pypdf reads
``PIL.__version__``) fails in whichever test file is collected next.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from unittest.mock import Mock

TESTS_DIR = Path(__file__).resolve().parent


def _is_pil(name: object) -> bool:
    return isinstance(name, str) and (name == "PIL" or name.startswith("PIL."))


def pil_module_names(source: str) -> list[tuple[int, str]]:
    """Every string literal in ``source`` that names PIL or one of its submodules."""
    return sorted(
        (node.lineno, node.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and _is_pil(node.value)
    )


def test_no_test_file_names_pil_as_a_module_to_stub():
    offenders = {}
    for path in sorted(TESTS_DIR.rglob("*.py")):
        if path == Path(__file__).resolve():
            continue
        found = pil_module_names(path.read_text(encoding="utf-8"))
        if found:
            offenders[str(path.relative_to(TESTS_DIR))] = found
    assert offenders == {}


def test_pil_in_this_process_is_not_a_mock():
    for name, module in list(sys.modules.items()):
        if _is_pil(name):
            assert not isinstance(module, Mock), name


def test_scan_reports_each_stub_shape_and_ignores_lookalikes():
    stubbed = (
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "for name in ('numpy', 'PIL', 'PIL.Image'):\n"
        "    sys.modules.setdefault(name, MagicMock())\n"
        "sys.modules['PIL.ImageDraw'] = MagicMock()\n"
    )
    assert pil_module_names(stubbed) == [(3, "PIL"), (3, "PIL.Image"), (5, "PIL.ImageDraw")]

    clean = (
        "FLAG = 'PILOT'\n"
        "OTHER = '_AUTOPILOT_DISABLED'\n"
        "# 'PIL' in a comment is not a literal\n"
        "from PIL import Image\n"
    )
    assert pil_module_names(clean) == []
