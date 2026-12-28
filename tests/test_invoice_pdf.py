"""Exact-money regression coverage for branded invoice PDF rendering."""

from __future__ import annotations

import inspect
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fpdf import FPDF

from atlas_brain.services import invoice_pdf
from atlas_brain.services.invoice_pdf import InvoicePDF, _line_total, _money, render_invoice_pdf


def _is_pil(name: str) -> bool:
    return name == "PIL" or name.startswith("PIL.")


def _import_pdf_reader():
    """Import pypdf's reader whatever an earlier test file left in sys.modules.

    Many test files put a mock under ``PIL`` while they are collected, and
    pypdf reads ``PIL.__version__`` on import, which a mock does not have.
    The mock entries are set aside for the import and put back exactly, so
    the files that rely on them see no change.
    """
    before = {name: module for name, module in sys.modules.items() if _is_pil(name)}
    stubbed = [name for name, module in before.items() if isinstance(module, Mock)]
    for name in stubbed:
        del sys.modules[name]
    try:
        from pypdf import PdfReader
    finally:
        if stubbed:
            for name in [name for name in sys.modules if _is_pil(name)]:
                del sys.modules[name]
            sys.modules.update(before)
    return PdfReader


PdfReader = _import_pdf_reader()


def test_this_file_imports_after_another_test_file_stubs_pil():
    script = (
        "import importlib.util, sys\n"
        "from unittest.mock import MagicMock\n"
        "stubs = {'PIL': MagicMock(), 'PIL.Image': MagicMock()}\n"
        "sys.modules.update(stubs)\n"
        "spec = importlib.util.spec_from_file_location('invoice_pdf_tests', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module\n"
        "spec.loader.exec_module(module)\n"
        "assert module.PdfReader.__module__.startswith('pypdf')\n"
        "left = {name: sys.modules[name] for name in sys.modules if module._is_pil(name)}\n"
        "assert left == stubs, sorted(left)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve())],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Decimal("10.005"), "$10.01"),
        ("10.004", "$10.00"),
        (9650, "$9,650.00"),
        ("96.50", "$96.50"),
        ("NaN", "$0.00"),
        ("Infinity", "$0.00"),
        ("1e999999", "$0.00"),
        ("not-money", "$0.00"),
    ],
)
def test_money_uses_finite_decimal_round_half_up(value, expected):
    assert _money(value) == expected


def test_line_total_uses_exact_cent_values_and_preserves_discount_order():
    total = _line_total(
        {
            "amount": "30.015",
            "discount": Decimal("0.005"),
            "unit_price": "10.005",
        },
        "3",
    )

    assert total == Decimal("30.01")


def test_rendered_pdf_uses_exact_money_for_line_tax_and_discount(monkeypatch):
    captured: list[str] = []
    original_cell = InvoicePDF.cell

    def capture_cell(self, *args, **kwargs):
        if "text" in kwargs:
            captured.append(str(kwargs["text"]))
        elif len(args) >= 3:
            captured.append(str(args[2]))
        return original_cell(self, *args, **kwargs)

    monkeypatch.setattr(InvoicePDF, "cell", capture_cell)

    pdf = render_invoice_pdf(
        {
            "invoice_number": "INV-2026-Mar-0001",
            "issue_date": date(2026, 3, 1),
            "due_date": date(2026, 3, 31),
            "customer_name": "Acme Office",
            "customer_email": "billing@example.test",
            "line_items": [
                {
                    "description": "Commercial cleaning",
                    "quantity": "3",
                    "unit_price": "10.005",
                    "amount": "30.015",
                    "discount": "0.005",
                }
            ],
            "subtotal": "30.015",
            "tax_amount": "0.005",
            "discount_amount": "0.005",
            "total_amount": "30.015",
            "metadata": {"tax_label": "Sales tax"},
            "status": "draft",
        }
    )

    assert pdf.startswith(b"%PDF-")
    assert "$10.01" in captured
    assert "$30.01" in captured
    assert "$30.02" in captured
    assert "$0.01" in captured
    assert "Sales tax:" in captured


def test_renderer_has_no_binary_float_money_conversion():
    assert "float(" not in inspect.getsource(invoice_pdf)


# ---------------------------------------------------------------------------
# Layout criteria from plans/PR-Invoice-PDF-Wrap-Contract.md.
#
# Each test renders a real invoice dict through render_invoice_pdf and reads
# the returned bytes with pypdf. Nothing here inspects the drawing calls.
# ---------------------------------------------------------------------------

_PT_PER_MM = 72 / 25.4
_LAYOUT_FIXTURE = Path(__file__).parent / "fixtures" / "invoice_pdf_layout_main.json"
_HALF_POINT_MM = 0.5 / _PT_PER_MM


@dataclass(frozen=True)
class Printed:
    """One string as the PDF prints it. Positions are millimetres."""

    page: int
    text: str
    left: float  # from the left edge of the page
    baseline: float  # from the top edge of the page
    font: str
    size: float  # points

    @property
    def right(self) -> float:
        # The reader pads a string with a space when there is a gap before it.
        return self.left + _text_width(self.text.strip(), self.font, self.size)


_METRICS = FPDF()


def _text_width(text: str, font: str, size: float) -> float:
    _METRICS.set_font("Helvetica", "B" if font.endswith("Bold") else "", size)
    return _METRICS.get_string_width(text)


def _printed(pdf_bytes: bytes) -> list[Printed]:
    found: list[Printed] = []
    for number, page in enumerate(PdfReader(io.BytesIO(pdf_bytes)).pages, start=1):
        height = float(page.mediabox.height)

        def visit(text, _cm, tm, font, size, number=number, height=height):
            if text.strip():
                found.append(
                    Printed(
                        page=number,
                        text=text,
                        left=tm[4] / _PT_PER_MM,
                        baseline=(height - tm[5]) / _PT_PER_MM,
                        font=str(font["/BaseFont"]),
                        size=float(size),
                    )
                )

        page.extract_text(visitor_text=visit)
    return found


def _short_invoice(dated: bool) -> dict[str, Any]:
    """An invoice whose every text value fits on one line, on one page."""

    items: list[dict[str, Any]] = [
        {"description": "Commercial cleaning", "quantity": "3", "unit_price": "10.00", "amount": "30.00"},
        {"description": "Window washing, ground floor", "flat_fee": "45.00"},
        {"description": "Carpet extraction", "quantity": "2", "rate": "12.50", "discount": "5.00"},
    ]
    if dated:
        for day, item in enumerate(items, start=1):
            item["date"] = f"03/{day:02d}/2026"
    return {
        "invoice_number": "INV-2026-0042",
        "issue_date": date(2026, 3, 1),
        "due_date": date(2026, 3, 31),
        "customer_name": "Acme Office",
        "customer_address": "12 Example Road, Springfield",
        "customer_phone": "555-0100",
        "customer_email": "billing@example.test",
        "contact_name": "Pat Example",
        "invoice_for": "March cleaning",
        "line_items": items,
        "subtotal": "95.00",
        "tax_amount": "5.00",
        "discount_amount": "2.00",
        "total_amount": "98.00",
        "metadata": {"tax_label": "Sales tax"},
        "notes": "Thank you for your business.",
        "status": "sent",
    }


@pytest.mark.parametrize("layout", ["undated", "dated"])
def test_short_invoice_prints_every_string_where_main_did(layout):
    """C8 / I5. The fixture was recorded from main at e25e32c13."""

    recorded = [Printed(*row) for row in json.loads(_LAYOUT_FIXTURE.read_text())[layout]]
    actual = _printed(render_invoice_pdf(_short_invoice(dated=layout == "dated")))

    unmatched = list(actual)
    for want in recorded:
        match = next(
            (
                got
                for got in unmatched
                if (got.page, got.text, got.font, got.size) == (want.page, want.text, want.font, want.size)
                and abs(got.left - want.left) <= _HALF_POINT_MM
                and abs(got.baseline - want.baseline) <= _HALF_POINT_MM
            ),
            None,
        )
        assert match is not None, f"moved or missing: {want}"
        unmatched.remove(match)
    assert unmatched == [], "strings main did not print"


# -- Page geometry the contract names, in millimetres --------------------------

_RIGHT_MARGIN = 200.0
_TABLE_RIGHT = 195.0  # the columns add up to 185 mm from the 10 mm margin
_BODY_TOP = 40.0  # where the page header leaves off
_LIMIT = 272.0  # nothing but the footer is printed below this
_BILL_TO_LEFT = 110.0
_LINE = 6.0  # one line of a table row or of the totals
_TOL = 0.1
# How far the baseline of 9 pt text sits below the top of its 6 mm line.
_ROW_BASELINE = _LINE / 2 + 0.3 * 9 / _PT_PER_MM
_DESCRIPTION_COLUMN = {False: (10.0, 95.0), True: (37.0, 105.0)}  # keyed by dated
_TOTALS = {"subtotal": "9001.00", "tax_amount": "11.11", "discount_amount": "22.22", "total_amount": "8989.89"}
_TOTALS_LINES = [("Subtotal:", "$9,001.00"), ("Sales tax:", "$11.11"), ("Discount:", "-$22.22"), ("Total Due:", "$8,989.89")]
_MISSING = object()


def _invoice(descriptions: list[Any], *, dated: bool, **fields: Any) -> dict[str, Any]:
    """One row per description. Row i totals $(100 + i).00, which no other row shares."""

    items = []
    for i, description in enumerate(descriptions):
        item: dict[str, Any] = {"flat_fee": str(100 + i)}
        if description is not _MISSING:
            item["description"] = description
        if dated:
            item["date"] = f"03/{i % 28 + 1:02d}/2026"
        items.append(item)
    return {
        "invoice_number": "INV-2026-0042",
        "customer_name": "Acme Office",
        "line_items": items,
        "metadata": {"tax_label": "Sales tax"},
        **_TOTALS,
        **fields,
    }


def _squash(text: str) -> str:
    return "".join(text.split())


def _top(row_text: Printed) -> float:
    return row_text.baseline - _ROW_BASELINE


def _body(printed: list[Printed]) -> list[Printed]:
    """Everything but the page header and the two footer lines."""

    return [p for p in printed if p.baseline > _BODY_TOP and not (p.size == 7.0 and p.baseline > _LIMIT + 5)]


def _between(printed: list[Printed], start: str, end: str) -> list[Printed]:
    texts = [p.text.strip() for p in printed]
    return _body(printed[texts.index(start) + 1 : texts.index(end)])


def _rows(printed: list[Printed]) -> list[Printed]:
    return _between(printed, "TOTAL", "Subtotal:")


def _column_text(strings: list[Printed], left: float, right: float) -> str:
    return "".join(_squash(p.text) for p in strings if left <= p.left < right)


def _only(strings: list[Printed], what: str) -> Printed:
    assert len(strings) == 1, f"{what}: printed {len(strings)} times"
    return strings[0]


def _row(printed: list[Printed], i: int) -> tuple[Printed, Printed, Printed]:
    """The first line, last line and total of row i, each of which must be printed exactly once."""

    rows = _rows(printed)
    first = _only([p for p in rows if f"R{i:03d}" in p.text], f"start of row {i}")
    last = _only([p for p in rows if f"E{i:03d}" in p.text], f"end of row {i}")
    total = _only([p for p in rows if p.text.strip() == f"${100 + i}.00" and p.font.endswith("Bold")], f"total of row {i}")
    return first, last, total


def _assert_in_order(haystack: str, texts: list[str]) -> None:
    """I1: each text is there whole, after the one before it. Whitespace is ignored."""

    at = 0
    for text in texts:
        found = haystack.find(_squash(text), at)
        assert found >= 0, f"missing, cut or out of order: {text[:50]!r}"
        at = found + len(_squash(text))


def _assert_only_footer_below_limit(printed: list[Printed]) -> None:
    assert [p for p in _body(printed) if p.baseline > _LIMIT] == []
    pages = max(p.page for p in printed)
    assert len([p for p in printed if p.size == 7.0 and p.baseline > _LIMIT + 5]) == 2 * pages


def _assert_description_inside_column(printed: list[Printed], dated: bool) -> None:
    """I2: no description text past its column, and nothing else printed inside it."""

    left, right = _DESCRIPTION_COLUMN[dated]
    for p in _rows(printed):
        if left <= p.left < right:
            assert p.right <= right + _TOL, f"runs past the column: {p.text[:40]!r}"
        elif not dated or p.left >= left:
            assert p.left >= right - _TOL


def _three_lines(i: int) -> str:
    return f"R{i:03d} first line\nmiddle line\nE{i:03d} last line"


@pytest.mark.parametrize("dated", [False, True])
def test_long_descriptions_print_in_full(dated):
    """C1 / I1."""

    words = "Deep clean of the third floor offices, the shared break room and both stairwells "
    descriptions = [
        (words * 6)[:length - 9] + f" ENDOF{length:03d}" for length in (67, 80, 400)
    ]
    assert [len(d) for d in descriptions] == [67, 80, 400]

    printed = _printed(render_invoice_pdf(_invoice(descriptions, dated=dated)))

    _assert_in_order(_column_text(_rows(printed), *_DESCRIPTION_COLUMN[dated]), descriptions)
    _assert_description_inside_column(printed, dated)


@pytest.mark.parametrize("dated", [False, True])
@pytest.mark.parametrize("description", ["W" * 45, "x" * 120], ids=["45-wide-letters", "one-120-letter-word"])
def test_wide_text_stays_inside_the_description_column(dated, description):
    """C2 / I2. 45 capital W pass the old character cut and are twice the column's width."""

    printed = _printed(render_invoice_pdf(_invoice([description, "R001 next E001"], dated=dated)))
    rows = _rows(printed)

    _assert_description_inside_column(printed, dated)
    _assert_in_order(_column_text(rows, *_DESCRIPTION_COLUMN[dated]), [description])
    lines = [p for p in rows if set(p.text.strip()) == {description[0]}]
    assert len(lines) > 1
    total = _only([p for p in rows if p.text.strip() == "$100.00" and p.font.endswith("Bold")], "total")
    assert total.baseline == pytest.approx(lines[0].baseline, abs=_TOL)
    assert total.right == pytest.approx(_TABLE_RIGHT - 1, abs=_TOL)


@pytest.mark.parametrize("dated", [False, True])
def test_row_is_as_tall_as_its_description_and_other_cells_sit_on_its_first_line(dated):
    """C3 / P1."""

    printed = _printed(render_invoice_pdf(_invoice([_three_lines(0), "R001 one line E001"], dated=dated)))
    first, last, total = _row(printed, 0)
    next_first, _, _ = _row(printed, 1)

    assert last.baseline == pytest.approx(first.baseline + 2 * _LINE, abs=_TOL)
    assert _top(next_first) == pytest.approx(_top(first) + 3 * _LINE, abs=_TOL)
    left, right = _DESCRIPTION_COLUMN[dated]
    other_cells = [
        p for p in _rows(printed)
        if p.page == first.page and first.baseline - _TOL <= p.baseline <= last.baseline + _TOL
        and not left <= p.left < right
    ]
    assert total in other_cells
    expected = ["03/01/2026", "1", "$0.00", "$100.00"] if dated else ["$100.00", "$100.00"]
    assert [p.text.strip() for p in other_cells] == expected
    assert all(p.baseline == pytest.approx(first.baseline, abs=_TOL) for p in other_cells)


@pytest.mark.parametrize("dated", [False, True])
def test_rows_that_fit_on_a_page_are_never_split(dated):
    """C4 / P2, I3, I4."""

    count, height = 40, 3 * _LINE
    printed = _printed(render_invoice_pdf(_invoice([_three_lines(i) for i in range(count)], dated=dated)))

    assert max(p.page for p in printed) > 2
    _assert_only_footer_below_limit(printed)
    previous = None
    for i in range(count):
        first, last, total = _row(printed, i)
        assert first.page == last.page == total.page
        assert last.baseline == pytest.approx(first.baseline + 2 * _LINE, abs=_TOL)
        assert total.baseline == pytest.approx(first.baseline, abs=_TOL)
        assert _top(first) + height <= _LIMIT + _TOL
        if previous is not None and previous.page == first.page:
            assert _top(first) == pytest.approx(_top(previous) + height, abs=_TOL)
        elif previous is not None:
            assert first.page == previous.page + 1
            assert _top(first) == pytest.approx(_BODY_TOP, abs=_TOL)
            assert _LIMIT - (_top(previous) + height) < height  # I4: it did not fit
        previous = first


@pytest.mark.parametrize(("count", "pages"), [(45, 2), (80, 3)])
def test_one_line_rows_take_as_many_pages_as_before(count, pages):
    """C4. The page counts are main's, measured at e25e32c13."""

    printed = _printed(render_invoice_pdf(_invoice([f"R{i:03d} item E{i:03d}" for i in range(count)], dated=False)))

    assert max(p.page for p in printed) == pages
    for i in range(count):
        _row(printed, i)
    _assert_only_footer_below_limit(printed)


@pytest.mark.parametrize("dated", [False, True])
def test_row_taller_than_a_page_is_split_between_lines(dated):
    """C5 / P3."""

    tall = "\n".join([f"R001 L{k:02d} line" for k in range(59)] + ["L59 line E001"])
    printed = _printed(render_invoice_pdf(_invoice(["R000 before E000", tall, "R002 after E002"], dated=dated)))
    rows = _rows(printed)
    left, right = _DESCRIPTION_COLUMN[dated]

    _assert_in_order(_column_text(rows, left, right), ["R000 before E000", tall, "R002 after E002"])
    lines = [_only([p for p in rows if f"L{k:02d} line" in p.text], f"line {k}") for k in range(60)]
    assert lines == sorted(lines, key=lambda p: (p.page, p.baseline))
    assert lines[-1].page > lines[0].page
    _assert_only_footer_below_limit(printed)
    for above, below in zip(lines, lines[1:]):
        if below.page == above.page:
            assert below.baseline == pytest.approx(above.baseline + _LINE, abs=_TOL)
        else:
            assert below.page == above.page + 1
            assert _top(below) == pytest.approx(_BODY_TOP, abs=_TOL)
            assert _LIMIT - (_top(above) + _LINE) < _LINE  # I4: less than one line left

    total = _only([p for p in rows if p.text.strip() == "$101.00" and p.font.endswith("Bold")], "total")
    assert (total.page, total.baseline) == (lines[0].page, pytest.approx(lines[0].baseline, abs=_TOL))
    before, _, _ = _row(printed, 0)
    after, _, _ = _row(printed, 2)
    assert _top(lines[0]) == pytest.approx(_top(before) + _LINE, abs=_TOL)
    assert (after.page, _top(after)) == (lines[-1].page, pytest.approx(_top(lines[-1]) + _LINE, abs=_TOL))


@pytest.mark.parametrize(("line_count", "moves_whole"), [(38, True), (39, False)])
def test_tallest_row_that_fits_a_page_moves_whole_and_one_line_more_is_split(line_count, moves_whole):
    """P2 / P3 boundary. An empty body holds 38 lines: (272 - 40) / 6."""

    tall = "\n".join(["R001 first"] + [f"L{k:02d} line" for k in range(line_count - 2)] + ["E001 last"])
    printed = _printed(render_invoice_pdf(_invoice(["R000 before E000", tall], dated=False)))
    before, _, _ = _row(printed, 0)
    first, last, _ = _row(printed, 1)

    _assert_only_footer_below_limit(printed)
    if moves_whole:
        assert (first.page, last.page) == (before.page + 1, before.page + 1)
        assert _top(first) == pytest.approx(_BODY_TOP, abs=_TOL)
        assert _top(last) == pytest.approx(_BODY_TOP + (line_count - 1) * _LINE, abs=_TOL)
    else:
        assert first.page == before.page
        assert _top(first) == pytest.approx(_top(before) + _LINE, abs=_TOL)
        assert last.page > first.page


def test_bill_to_values_wrap_inside_the_block():
    """C6 / P4."""

    values = {
        "customer_name": "Northfield Regional Community Health Partnership NAMEEND",
        "customer_address": "Suite 400, 1250 West Example Boulevard, North Springfield, IL 62000 ADDREND",
        "customer_phone": "555-0100 extension 4471, ask for the facilities desk before noon PHONEEND",
        "customer_email": "facilities.accounts.payable.northfield.regional.partnership@billing.example.test",
        "contact_name": "Pat Example, Director of Facilities and Regional Operations Planning CONTACTEND",
        "invoice_for": "March cleaning of the administration wing, the clinic annex and all three car parks FOREND",
    }
    assert len(values["invoice_for"]) == 90
    printed = _printed(render_invoice_pdf(_invoice(["R000 item E000"], dated=False, **values)))
    block = _between(printed, "BILL TO", "DESCRIPTION")

    _assert_in_order(_column_text(block, _BILL_TO_LEFT, _RIGHT_MARGIN), list(values.values()))
    for p in block:
        assert p.left >= _BILL_TO_LEFT and p.right <= _RIGHT_MARGIN + _TOL, f"outside the block: {p.text[:40]!r}"
    for label, ends_with in (("Attn:", "CONTACTEND"), ("For:", "FOREND")):
        start = next(i for i, p in enumerate(block) if p.text.strip() == label)
        end = next(i for i, p in enumerate(block) if p.text.strip().endswith(ends_with))
        value_lines = block[start + 1 : end + 1]
        assert len(value_lines) > 1
        assert all(p.left == pytest.approx(_BILL_TO_LEFT + 12 + 1, abs=_TOL) for p in value_lines)
        assert value_lines[0].baseline == pytest.approx(block[start].baseline, abs=_TOL)
    heading = _only([p for p in printed if p.text.strip() == "DESCRIPTION"], "table heading")
    assert heading.baseline - 5 > max(p.baseline for p in block)


@pytest.mark.parametrize("address", [None, "12 Example Road"], ids=["rows-from-69mm", "rows-from-74mm"])
@pytest.mark.parametrize("count", range(28, 35))
def test_totals_are_never_split_across_pages(count, address):
    """C7 / P5, I3, I4. On main, 30, 31 and 32 items split them.

    The address line moves the rows down 5 mm. With it, 29 rows leave 24 mm: room
    for the four lines but not for the gap above them, so the totals move.
    """

    invoice = _invoice([f"R{i:03d} item E{i:03d}" for i in range(count)], dated=False, customer_address=address)
    printed = _printed(render_invoice_pdf(invoice))
    labels = [_only([p for p in printed if p.text.strip() == label], label) for label, _ in _TOTALS_LINES]
    values = [_only([p for p in printed if p.text.strip() == value], value) for _, value in _TOTALS_LINES]

    assert len({p.page for p in labels}) == 1
    for (label, value), (above, _) in zip(zip(labels, values), [(None, None)] + list(zip(labels, values))):
        assert (value.page, value.baseline) == (label.page, pytest.approx(label.baseline, abs=_TOL))
        if above is not None:
            assert label.baseline > above.baseline
    _assert_only_footer_below_limit(printed)

    last_row, _, _ = _row(printed, count - 1)
    subtotal_top = _top(labels[0])
    room = _LIMIT - (_top(last_row) + _LINE)
    if address and count == 29:
        assert room == pytest.approx(len(_TOTALS_LINES) * _LINE, abs=_TOL)  # the lines fit, the gap does not
    # They stay when the gap and the lines fit, and only then (I4).
    assert (labels[0].page == last_row.page) == (room + _TOL >= 4 + len(_TOTALS_LINES) * _LINE)
    if labels[0].page == last_row.page:
        assert subtotal_top == pytest.approx(_top(last_row) + _LINE + 4, abs=_TOL)
    else:
        assert labels[0].page == last_row.page + 1
        assert subtotal_top == pytest.approx(_BODY_TOP, abs=_TOL)


# (class, text as stored, the lines it prints as). The closed list from the contract.
# Where the lines depend on the column's width, the text is given whole instead.
_TEXT_CLASSES = [
    ("missing", _MISSING, []),
    ("empty", "", []),
    ("spaces-only", "   ", []),
    ("one-line", "Window washing", ["Window washing"]),
    ("many-lines", "word " * 80, "word " * 80),
    ("word-wider-than-column", "x" * 300, "x" * 300),
    ("lf", "one\ntwo", ["one", "two"]),
    ("crlf", "one\r\ntwo", ["one", "two"]),
    ("cr", "one\rtwo", ["one", "two"]),
    ("blank-lines", "\none\n\n\ntwo\n", ["one", "two"]),
    ("tabs", "left\tright\t\tend", ["left right  end"]),
    ("no-glyph", "a\x00b\x07c\x0bd\x0ce\x1ff\x7fg\x85h\u00adi", ["abcdefghi"]),
    ("outside-latin-1", "caf\u00e9 \u4e2d\u6587 \U0001f600 a\u2014b \u201cq\u201d", ['caf\u00e9 ?? ? a--b "q"']),
    ("5000-characters", "lorem ipsum " * 416 + "end.", "lorem ipsum " * 416 + "end."),
    ("taller-than-a-page", "\n".join(f"line {k}" for k in range(60)), [f"line {k}" for k in range(60)]),
]


def _assert_prints_as(strings: list[Printed], shown: list[str] | str, times: int = 1) -> None:
    """I1 for one text class: the exact lines, or the whole text when the lines depend on width."""

    if isinstance(shown, list):
        assert [p.text.strip() for p in strings] == shown * times
    else:
        assert "".join(_squash(p.text) for p in strings) == _squash(shown) * times


@pytest.mark.parametrize("dated", [False, True])
@pytest.mark.parametrize(("stored", "shown"), [c[1:] for c in _TEXT_CLASSES], ids=[c[0] for c in _TEXT_CLASSES])
def test_any_description_text_renders_whole_and_inside_its_column(dated, stored, shown):
    """C9 / I1, I2, I6 for the line-item description."""

    pdf_bytes = render_invoice_pdf(_invoice(["R000 before E000", stored, "R002 after E002"], dated=dated))

    assert pdf_bytes.startswith(b"%PDF")
    printed = _printed(pdf_bytes)
    left, right = _DESCRIPTION_COLUMN[dated]
    column = [p for p in _rows(printed) if left <= p.left < right]
    assert (column[0].text.strip(), column[-1].text.strip()) == ("R000 before E000", "R002 after E002")
    _assert_prints_as(column[1:-1], shown)
    _assert_description_inside_column(printed, dated)
    _assert_only_footer_below_limit(printed)
    _only([p for p in _rows(printed) if p.text.strip() == "$101.00" and p.font.endswith("Bold")], "its total")


_BILL_TO_FIELDS = ("customer_name", "customer_address", "customer_phone", "customer_email", "contact_name", "invoice_for")


@pytest.mark.parametrize(("stored", "shown"), [c[1:] for c in _TEXT_CLASSES], ids=[c[0] for c in _TEXT_CLASSES])
def test_any_bill_to_text_renders_whole_and_inside_the_block(stored, shown):
    """C9 / I1, I2, I6 for the six Bill To values."""

    fields = {} if stored is _MISSING else {name: stored for name in _BILL_TO_FIELDS}
    invoice = _invoice(["R000 item E000"], dated=False)
    del invoice["customer_name"]
    pdf_bytes = render_invoice_pdf({**invoice, **fields})

    assert pdf_bytes.startswith(b"%PDF")
    printed = _printed(pdf_bytes)
    block = _between(printed, "BILL TO", "DESCRIPTION")
    assert all(p.left >= _BILL_TO_LEFT and p.right <= _RIGHT_MARGIN + _TOL for p in block)
    _assert_prints_as([p for p in block if p.text.strip() not in ("Attn:", "For:")], shown, len(_BILL_TO_FIELDS))
    _assert_only_footer_below_limit(printed)
    _row(printed, 0)
