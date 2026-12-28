"""Exact-money regression coverage for branded invoice PDF rendering."""

from __future__ import annotations

import inspect
import io
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fpdf import FPDF
from pypdf import PdfReader

from atlas_brain.services import invoice_pdf
from atlas_brain.services.invoice_pdf import InvoicePDF, _line_total, _money, render_invoice_pdf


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
        return self.left + _text_width(self.text, self.font, self.size)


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
