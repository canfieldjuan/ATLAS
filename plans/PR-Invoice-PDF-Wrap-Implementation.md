# PR-Invoice-PDF-Wrap-Implementation

## Why this slice exists

It implements the accepted contract `plans/PR-Invoice-PDF-Wrap-Contract.md`
(P1 to P5, with amendment 1). The operator accepted it on 2026-12-27
("Accept, implement it").

This is over the 400-line target. The renderer change is about 100 lines.
The rest is the contract's evidence: the criteria as tests, a recorded
layout from main, and this plan. Shipping the renderer without them would
ship unproved layout.

### Problem-derived contract

The contract holds the measurements. In short, on main (e25e32c13):

1. Line-item descriptions are cut at 45 or 55 characters
   (`atlas_brain/services/invoice_pdf.py:257`, `:262` on main). The cut
   counts characters, so text under it can still be wider than its column.
2. The six Bill To values are printed as single lines that run off the page
   (`:179-208` on main).
3. Page breaks are left to the library, which breaks between any two cells.
   With 30 one-line items plus tax and discount, "Total Due" is alone on
   page 2.

The correct fix must touch:
1. The line-item table: descriptions wrapped inside their column.
2. The Bill To block: values wrapped inside the block.
3. The page breaks: decided by the renderer, at the edge of a row and of
   the totals.

Must not change: the contract's list. Money text, the invoice fields read,
column widths and headings, fonts and colors, header, footer, notes, the
status line, the function's signature, its five callers, stored PDFs,
runtime dependencies, configuration and schema.

## Scope (this PR)

Ownership lane: invoicing/invoice-pdf
Slice phase: Vertical slice
Max files: 7

- **Renderer** (`atlas_brain/services/invoice_pdf.py`), four small helpers
  and three call sites:
  - `_plain` gives the contract's normalized text.
  - `_wrap` asks fpdf2 for the lines that fit a width in the current font.
    Nothing is drawn.
  - `_print_wrapped` prints a Bill To value, one cell per line.
  - `_keep_together` asks fpdf2 whether a height fits and starts a new page
    when it does not.
- **Tests** (`tests/test_invoice_pdf.py`,
  `tests/fixtures/invoice_pdf_layout_main.json`): C1 to C9, reading the
  rendered PDF with pypdf. The 11 existing tests are unchanged.
- **CI**: pypdf 7.4.2 pinned in `requirements.unit_gate.txt`, the existing
  test-only requirements file. The two jobs that run this test file without
  installing that file now install it.

### Review Contract

- Acceptance criteria (contract numbering), all in
  `tests/test_invoice_pdf.py`:
  - **C8, first.** `test_short_invoice_prints_every_string_where_main_did`
    (`:249`). It is this branch's first commit, with its fixture and no
    renderer change, and it passed there on main's renderer. It passes
    unchanged on this one.
  - **C1.** `test_long_descriptions_print_in_full` (`:384`).
  - **C2.** `test_wide_text_stays_inside_the_description_column` (`:401`).
  - **C3.**
    `test_row_is_as_tall_as_its_description_and_other_cells_sit_on_its_first_line`
    (`:417`).
  - **C4.** `test_rows_that_fit_on_a_page_are_never_split` (`:439`) and
    `test_one_line_rows_take_as_many_pages_as_before` (`:464`).
  - **C5.** `test_row_taller_than_a_page_is_split_between_lines` (`:476`).
  - **P2/P3 boundary, added.**
    `test_tallest_row_that_fits_a_page_moves_whole_and_one_line_more_is_split`
    (`:506`): 38 lines move whole, 39 are split.
  - **C6.** `test_bill_to_values_wrap_inside_the_block` (`:525`).
  - **C7.** `test_totals_are_never_split_across_pages` (`:556`), for 28 to
    34 rows at two starting heights. One case leaves room for the four
    lines but not the gap above them.
  - **C9.** `test_any_description_text_renders_whole_and_inside_its_column`
    (`:621`) and `test_any_bill_to_text_renders_whole_and_inside_the_block`
    (`:641`), over the 15 text classes. Where the printed lines do not
    depend on the column's width, the test asserts the exact lines.
  - **C10.** The 11 earlier tests in this file and
    `test_pdf_artifact_service_tracks_every_renderer_field_without_delivery_imports`
    (`tests/test_commercial_billing_approvals.py:2739`), unmodified.
- The file against three renderers, in a scratch copy:

  The three rows were measured on the 89 tests the file had before the
  import test described under Intentional was added.

  | Renderer | Result |
  |---|---|
  | This PR | 89 passed |
  | main (e25e32c13) | 51 failed, 38 passed |
  | The unmerged attempt (8d41c9809) | 39 failed, 50 passed |

  On main the passing new tests are C8, the one-line page counts, and the
  totals cases that main does not split. Its totals fail at 30, 31 and 32
  rows, as the contract measured.
- Mutation runs. Each was applied to a scratch copy of this renderer and
  run against the whole file:

  | Mutant | Tests that fail |
  |---|---|
  | M1: wrap by 45 characters, not by width | C2, C9 (7) |
  | M2: rows not kept together | C4, boundary (3) |
  | M3: over-tall row cut to one page | C5, C9, boundary (7) |
  | M4: over-tall row refused | C5, C9, boundary (7) |
  | M5: totals not kept together | C7 (6) |
  | M6: gap left out of the totals fit test | C7 (1) |
  | M7: gap kept after the totals move | C7 (9) |
  | M8: glyphless characters kept | C9 (3) |
  | M9: CR and tab not normalized | C9 (6) |
  | M10: "For:" continuation under the label | C6, C8 (3) |
  | M11: customer name not wrapped | C6, C9 (9) |
  | M12: total repeated on every line | C3 (2) |
  | M13: fits-a-page test off by one line | boundary (1) |
  | M14: continuation lines at the row's left edge | C1, C2, C3, C5, C9 (13) |

  No mutant survived. An earlier version of the C9 tests let M9 through,
  because they ignored all whitespace. They now assert exact lines.
- Reachability: every test calls the one public function with an invoice
  dict and reads the bytes it returns.
- Affected surfaces: the PDF attached to invoice and reminder emails, the
  PDF the export tool returns, and the PDFs commercial billing stores from
  now on.
- Risk areas:
  - An invoice with long text now has more pages than before.
  - A stored commercial-billing PDF keeps its old bytes. The same invoice
    rendered fresh can now differ from its stored copy.
  - Running processes keep the old renderer until restarted.
- Reviewer rules triggered: R1, R2, R3 (invoicing).

Review lines:
- `mechanism:` fpdf2's own line splitting and page-break test | fpdf2's
  table builder | justified. It raises on a row taller than a page and
  redraws the table's look (contract, Mechanism).
- `restriction:` rows and totals kept on one page | an amount must stay
  with its text | kept. No length limit is added.
- `effect-trace:` text in full, inside its column | the two character cuts
  and the single-line cells | removed; C1, C2 and C6 fail on main and pass
  here.
- `boundary-probe:` 38 and 39 lines; 28 to 34 rows at two heights; text
  classes from empty to 5,000 characters. All pass here.

### Deployed-config probing

N/A: no config key changes. The new renderer is used only after a restart
of each process that renders invoices: `atlas-api.service` (monthly run,
reminders) and the invoicing MCP servers (send, export). Operator steps.

### Files touched

- `.github/workflows/atlas_invoicing_checks.yml`
- `.github/workflows/repo_wide_unit_backstop.yml`
- `atlas_brain/services/invoice_pdf.py`
- `plans/PR-Invoice-PDF-Wrap-Implementation.md`
- `requirements.unit_gate.txt`
- `tests/fixtures/invoice_pdf_layout_main.json`
- `tests/test_invoice_pdf.py`

## Mechanism

- **Line breaking.** `_wrap` calls fpdf2's `multi_cell` as a dry run that
  returns lines. The renderer then prints one cell per line. The library
  measures in the font that is set, so the 11 pt bold customer name wraps
  by its own width.
- **Rows.** A row's height is its line count times 6 mm.
  - When that fits an empty page, `_keep_together` gets the whole height.
  - When it does not, `_keep_together` gets one line, before every line.
  - The row's other cells are printed with the first line only. The rule
    is drawn once, after the last line.
- **Totals.** The lines are collected first. `_keep_together` gets the gap
  plus all of them. The gap is printed only when they stay on the page.
- **Bill To.** Each value goes through `_print_wrapped` from its own left
  edge to the right margin. The labelled values start where the label
  cell ends.
- **Limits.** The page limit and the body's top are read from fpdf2 after
  the first page is added. No limit is copied into the renderer.

## Intentional

- **The test file imports pypdf through a small helper.** 27 other test
  files put a mock under `PIL` in `sys.modules` while they are collected,
  and pypdf reads `PIL.__version__` on import. In the full suite that made
  this whole file fail to collect (the first unit-gate run on this PR). The
  helper sets the mock entries aside for the import and puts them back
  exactly. `test_this_file_imports_after_another_test_file_stubs_pil`
  (`:53`) proves both halves in a fresh interpreter. The stubbing itself is
  the upstream cause and is not changed here; see Deferred.
- **`requirements.unit_gate.txt`, not `requirements.txt`.** pypdf is a
  test-only reader. The file already holds test-only pins.
- **The nightly backstop installs that file too.** It runs the whole unit
  suite, including this test file. This also gives it scapy, which it
  lacked.
- **Control characters and soft hyphens are dropped from descriptions and
  Bill To values only.** Notes, dates and labels print as before.
- **C7 covers more than the contract's 29 to 34.** The second starting
  height is the only place the gap rule shows.

## Deferred

- 27 test files stub `PIL` (and other installed packages) in `sys.modules`
  at import time, so what a later file imports depends on collection
  order. Removing those stubs is its own slice across those files.
- From the contract: the table heading and invoice number on later pages;
  the line-item date and the tax label; a length limit at the writers.
- **Found while testing, and the same on main:** when Bill To has only a
  customer name, the table heading is drawn over the phone and email lines
  of the From block. The table starts below Bill To, not below the taller
  of the two blocks. I5 freezes short invoices here, so it needs its own
  contract line.
- Restarting the processes that render invoices. Operator steps.

Parked hardening: none.

## Verification

- `tests/test_invoice_pdf.py`: 90 passed alone, and 156 passed in either
  order with `tests/test_b2b_churn_mcp.py`, one of the files that stubs
  `PIL`. With a plain `from pypdf import PdfReader` the import test fails.
  Run with pypdf 7.4.2 from a scratch
  install. The shared virtualenv does not have pypdf yet.
- The twelve test files that touch the renderer, without database-bound
  tests: 592 passed, 152 skipped.
- The tests that read the changed workflow and requirements files: 50
  passed.
- The three-renderer comparison and the 14 mutation runs above.
- One made-up invoice rendered and looked at, page by page: wrapped rows,
  the rule under each multi-line row, the wrapped Bill To block, and the
  totals whole on page 2. The operator has the file.
- The ASCII check on Python files passed.
- A private-data scan of the diff found no customer names, invoice numbers
  or amounts. Every invoice in the tests and the fixture is made up.

## Estimated diff size

| File | LOC |
|---|---:|
| `.github/workflows/atlas_invoicing_checks.yml` | 4 |
| `.github/workflows/repo_wide_unit_backstop.yml` | 2 |
| `atlas_brain/services/invoice_pdf.py` | 99 |
| `plans/PR-Invoice-PDF-Wrap-Implementation.md` | 250 |
| `requirements.unit_gate.txt` | 1 |
| `tests/fixtures/invoice_pdf_layout_main.json` | 114 |
| `tests/test_invoice_pdf.py` | 563 |
| **Total** | **1033** |
