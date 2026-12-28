# PR-Invoice-PDF-Wrap-Contract

## Why this slice exists

A behavioral contract for how the invoice PDF prints long text and where it
breaks pages. The operator asked for it on 2026-12-27 ("Write the
contract"). Its implementation needs the operator's acceptance first.

An unmerged local attempt at wrapping (8d41c9809, branch
`claude/invoice-pdf-wrap-descriptions`, never pushed) showed the problem is
larger than one cut-off string. It printed every description in full, and it
turned a 2-page invoice into 26 pages. This contract is written from the
problem, not from that diff.

At just over 400 lines this is past the 400-line target. It is one
document, and no part of it stands alone.

All measurements below ran on 2026-12-27 against main (e25e32c13) with
made-up invoices. The PDFs were read back with poppler 24.02.0.

### Problem-derived contract

1. **Descriptions are cut.**
   - The line-item table prints the first 45 characters of a description
     when the invoice has dated lines
     (`atlas_brain/services/invoice_pdf.py:257`) and the first 55 otherwise
     (`:262`). The rest is dropped.
   - Measured: a 67-character description on a dated invoice and an
     80-character one on an undated invoice both lost their endings. Of 30
     rows with descriptions of 95 to 97 characters, none showed its ending.
   - The invoice email prints the description in full
     (`atlas_brain/templates/email/invoice.py:99`, `:313`). The email and
     its attached PDF can disagree about what was billed.
   - No writer limits the length. The monthly run builds descriptions from
     the service name
     (`atlas_brain/autonomous/tasks/monthly_invoice_generation.py:290`,
     `:308`, `:774`), and `line_items` is free JSON
     (`atlas_brain/storage/migrations/045_invoices.sql:19`).
2. **The cut counts characters, not width.** The description column is
   68 mm wide on a dated invoice and 85 mm otherwise (`invoice_pdf.py:229`,
   `:232`). At the table's 9 pt font, 45 capital W measure 134.9 mm. A
   description under the cut can still be wider than its column.
3. **Bill To values run off the page.**
   - Customer name, address, phone, email, contact and the "For:" value are
     each printed as one line starting 110 mm from the left edge
     (`invoice_pdf.py:179-208`). The page is 210 mm wide with a 10 mm
     margin.
   - Measured: a 90-character "For:" value is 130.9 mm wide against 78 mm
     available. Its ending was not in the PDF's text.
   - Only the "For:" value was measured. The other five use the same call
     and the same starting point.
4. **Nothing keeps related lines on one page.**
   - The renderer turns on the library's automatic page break
     (`invoice_pdf.py:142`). That break fires between any two cells. It
     knows nothing about rows or the totals.
   - Measured on main, with one-line items plus a tax line and a discount
     line: 30 items put "Total Due" alone on page 2. 31 items put
     "Discount" and "Total Due" there. 32 items put "Tax", "Discount" and
     "Total Due" there.
5. **The local attempt shows what wrapping breaks.** It wrapped the
   description, then moved back up to print the rest of the row. Once a
   description crossed a page break, every later row started below the
   page's limit, on a page of its own.
   - Measured on that commit: 45 one-line items made 26 pages (2 on main).
     The 30 rows from problem 1 made 29 pages at two lines each, and 40
     pages on a dated invoice at three lines each. Main makes 2 pages for
     both.

The correct fix must touch:
1. The line-item table. Descriptions print in full, wrapped inside their
   column.
2. The Bill To block. Its values print in full, wrapped inside the block.
3. The page breaks. The renderer decides them at the edges of a row and of
   the totals, not between cells.

Must not change:
- Money: every amount's text, rounding and column.
- Which invoice fields the renderer reads.
  `tests/test_commercial_billing_approvals.py:2739` ties that set to the
  commercial billing fingerprint.
- The column widths, the headings, and the rule that picks the dated or
  undated table (`invoice_pdf.py:226-233`).
- Fonts, sizes, colors, the page header and footer, the notes block and the
  status line.
- The function's name, input and output: an invoice dict in, PDF bytes out.
- The five callers and what each does when rendering fails
  (`atlas_brain/mcp/invoicing_server.py:2218`, `:2353`;
  `atlas_brain/autonomous/tasks/monthly_invoice_generation.py:503`;
  `atlas_brain/autonomous/tasks/invoice_payment_reminders.py:214`;
  `atlas_brain/services/commercial_billing_invoice_pdfs.py:425`).
- PDFs already stored. Commercial billing reuses a stored PDF while the
  invoice's data is unchanged (`commercial_billing_invoice_pdfs.py:298`,
  `:372`). The fingerprint covers the data, not the layout, so stored files
  keep their old bytes.
- Runtime dependencies, configuration and the schema.

## Scope (this PR)

Ownership lane: invoicing/invoice-pdf
Slice phase: Vertical slice
Max files: 1

Contract only, no runtime change. One implementation slice follows, citing
this document as the accepted contract.

### Terms

- **Body:** the part of a page where content may be printed. It runs from
  where the page header leaves off (40 mm from the top) to the page limit
  (25 mm above the bottom edge, 272 mm on the current page size). The
  footer sits below the limit.
- **Row:** one line item's cells.
- **Totals:** the lines "Subtotal", the tax line and "Discount" when
  present, and "Total Due".
- **Normalized text:** a value after the renderer's existing character
  replacement (`invoice_pdf.py:47-51`), with CRLF and CR turned into LF,
  each tab turned into one space, and characters that have no glyph removed:
  control characters other than LF, and soft hyphens.

### Behavior

- **P1. A description prints in full, inside its column.**
  - Every character of the normalized description is printed. Nothing is
    cut at 45 or 55.
  - It wraps between words. A word wider than the column breaks inside the
    word. A line break in the text starts a new line.
  - The row is as tall as its description: one 6 mm line per printed line.
    A missing or empty description gives a one-line row, as today.
  - The row's other cells (date, rate, quantity, flat fee, discount, total)
    print once, level with the first line. Their text and columns are
    today's.
  - The rule under the row is drawn once, below its last line.
  - A description that fits on one line prints where it does today.
- **P2. A row that fits on a page is never split.**
  - When a row is taller than the space left in the body, and no taller
    than an empty body, the whole row starts at the top of the next body.
  - After any page break, the next row starts at the top of the new body,
    and each later row follows directly below the one before it.
- **P3. A row taller than an empty body is split between lines.**
  - It starts where it is when at least one line fits there. Otherwise it
    starts at the top of the next body.
  - It fills each body down to the limit and continues at the top of the
    next. No line is split, repeated or dropped.
  - Its other cells print once, with the first line.
- **P4. Bill To values print in full, inside the block.**
  - This covers customer name, address, phone, email, contact and the
    "For:" value.
  - Each wraps between 110 mm from the left edge and the right margin,
    under the same rules as P1, in the font it is printed in.
  - Continuation lines of the contact and "For:" values start under the
    value, not under the "Attn:" or "For:" label.
  - Everything below moves down by the lines added. The table still starts
    below the block's last line.
- **P5. The totals stay on one page.** When they do not all fit in the
  space left, they all start at the top of the next body. The 4 mm gap
  above them counts as part of them for this test. After a move there is no
  gap, as on main today.

### Invariants

- **I1. Complete.** The normalized text of every description and Bill To
  value appears in the PDF's text, whole and in order. The comparison
  ignores whitespace, because a wrapped line ends where a space was.
- **I2. Contained.** Every printed word lies on the page. Description words
  lie inside the description column. Bill To words lie between 110 mm and
  the right margin. Only the footer is printed below the limit.
- **I3. Ordered and once.** Rows appear in the order of `line_items`. Each
  row's amounts and each totals line appear exactly once. The totals follow
  the last row.
- **I4. No wasted pages.** On every page but the last, the space left in
  the body is smaller than the row or the totals that start the next page.
  A P3 row leaves less than one line.
- **I5. Short invoices are unchanged.** When every description and Bill To
  value fits on one line and the totals fit below the last row, every word
  is where main prints it today.
- **I6. Always a PDF.** For any description or Bill To text, of any length
  and any characters, the renderer returns a PDF and does not raise.

### Failure cases

- **F1.** A missing, empty or blank description: a one-line row with an
  empty description cell.
- **F2.** A line item that is not an object, or a string that does not
  parse as one: skipped, as today (`invoice_pdf.py:216-224`).
- **F3.** A word wider than its column: broken inside the word (P1). I2
  holds.
- **F4.** A description taller than a page: P3.
- **F5.** Characters outside Latin-1: replaced as today, then wrapped.
- **F6.** A Bill To value long enough to pass the limit on page 1: it
  continues at the top of the next body. I1 and I2 hold.
- **F7.** The renderer still raises on input it cannot read at all, for
  example an invoice that is not a dict. Each caller's handling is
  unchanged.

### Concurrency

- The renderer is a synchronous function of its input. Each call builds its
  own document object, and the module holds only constants. The
  implementation adds no module state.
- Callers run it inside async code without yielding, as today. A longer
  invoice takes longer to render. No lock, file or network call is added.

### Review Contract

This PR is reviewed as a contract: is each behavior decidable, and can each
criterion settle it?
- Acceptance criteria. Each one renders a real invoice dict through the
  real renderer and reads the returned bytes with a PDF reader: page count,
  text, and each word's position. None asserts the renderer's drawing
  calls.
  - **C1, I1 for descriptions.** Dated and undated invoices with
    descriptions of 67, 80 and 400 characters, each ending in its own
    marker. Every description's normalized text is in the PDF, in order. On
    main this fails: the endings are missing.
  - **C2, I2 for descriptions.** A description of 45 capital W, and one
    unbroken 120-character word. Every description word lies inside the
    column, and the row's amounts are in their own columns.
    - Mutation: wrapping by a character count instead of the measured
      width fails the 45 W case.
  - **C3, P1 row shape.** A three-line description followed by a one-line
    row. The first row's date, quantity and amounts are level with its
    first line. The second row starts 18 mm below the start of the first.
  - **C4, P2 and I4.** Enough three-line rows to fill more than two pages,
    dated and undated.
    - Each row's first line, last line and total are on one page.
    - The first row of every later page starts at the top of the body.
    - Only the footer is below the limit. I4 holds on every page.
    - Unchanged from main for one-line rows: 45 items make 2 pages and 80
      make 3.
    - Mutation: letting the library break inside a row and then moving back
      up, as 8d41c9809 does, fails all four checks.
  - **C5, P3.** One description of 60 lines between two ordinary rows.
    - Its lines appear once each, in order, across the pages.
    - Its amounts appear once, on the page of its first line.
    - The next row follows its last line. Nothing is below the limit.
    - Mutation: refusing or cutting an over-tall row fails it.
  - **C6, P4.** A 90-character "For:" value, a 70-character address, a
    60-character name, a long contact, and an email with no break point.
    - Each value's text is complete.
    - Every word lies between 110 mm and the right margin.
    - Continuation lines of the contact and "For:" values start under the
      value. The table heading starts below the block.
    - On main this fails: the "For:" ending is missing.
  - **C7, P5.** For 29 to 34 one-line items with tax and discount, the four
    totals lines are on one page, in order, once each. On main this fails
    at 30, 31 and 32.
  - **C8, I5.** Word positions recorded from main (e25e32c13) for one
    undated and one dated short invoice, compared within 0.5 pt. The test
    is written first and must pass on main unchanged, then on the
    implementation.
  - **C9, I6 and the text classes.** One table-driven test over every class
    in the closure declaration below. For each: the result is a PDF, and
    I1 and I2 hold.
  - **C10, must-not-change.** The 11 tests in `tests/test_invoice_pdf.py`
    and the field-set test at
    `tests/test_commercial_billing_approvals.py:2739` pass unmodified.
  - **Not settled by a test:** the rule under a multi-line row. A PDF
    reader that returns text does not return drawn lines. The
    implementation PR attaches one rendered sample for the operator to
    look at.
- Reachability: every caller reaches the changed code through the one
  public function. The criteria call that function.
- Affected surfaces (this PR): `plans/` only.
- Risk areas:
  - text lost or printed outside its column or page;
  - a page count that grows without content to fill it;
  - an amount separated from its description, or totals split across
    pages;
  - a change to how today's short invoices look.
- Reviewer rules triggered: R14. The implementation slice triggers R1, R2
  and R3 (invoicing).

### Restriction review

- **A row that fits on a page is not split (P2).**
  - Costs up to one row's height of blank space at the foot of a page.
  - Need: a row read across a page break puts its amount on one page and
    part of its text on another. Kept.
- **The totals are not split (P5).**
  - Costs up to 28 mm of blank space: a 4 mm gap and four 6 mm lines.
  - Need: the measured case, "Total Due" alone on a page. Kept.
- **Short invoices are frozen (I5).**
  - Excludes incidental layout drift.
  - Need: customers already hold invoices in this layout. Kept.
- **Corrected out: a length limit, or refusing an over-tall row.**
  - A render failure blocks the send (`invoicing_server.py:2217-2222`) and
    drops the attachment from a reminder
    (`invoice_payment_reminders.py:213-224`).
  - No writer limits the text today. P3 prints it instead. Not imposed.

### Mechanism

- **Line breaking: the library measures.** Lines come from the library's
  own text layout in the font being printed, never from a character count.
  The 45 and 55 cuts are removed, not raised.
- **Page breaks: the renderer asks before it prints.** It asks the library
  whether a row or the totals fit, and moves to the next page first when
  they do not. The automatic break cannot fire inside a row or the totals.
  The limit is the library's own value, not a copied number.
- **Stronger mechanisms in the library, and why not:**
  - Its table builder wraps cells and breaks pages by row. Measured on
    2.8.7: it raises `ValueError` for a row taller than a page, which
    breaks I6. It also draws its own borders and padding, which breaks I5.
    Rejected.
  - Its keep-together block is allowed for a row or totals that fit on a
    page. It cannot carry P3, which must place each line.
- **Missed input class:** none known inside the closure below. Text outside
  it is listed there.
- **Evidence needs a PDF reader that returns word positions.** The
  repository has none: no requirements file lists one, and the probes here
  used poppler, which CI does not install. The implementation adds one
  pure-Python reader as a test-only install where
  `tests/test_invoice_pdf.py` runs
  (`.github/workflows/atlas_invoicing_checks.yml:255`, `:364`). If it
  cannot report positions, this contract is amended before any code.

### Closure declarations

- **Free text the renderer prints: CLOSED, ENUMERATED.**
  - Covered: line-item description (P1 to P3); customer name, address,
    phone, email, contact and "For:" (P4).
  - Already wraps: notes (`invoice_pdf.py:318`).
  - Not covered, with the reason:
    - Line-item date. The monthly run writes MM/DD/YYYY
      (`monthly_invoice_generation.py:289`, `:307`, `:773`), which fits the
      27 mm column. A longer free-text date can still overrun it.
    - Tax label. It comes from invoice metadata and prints in a 35 mm
      label cell.
    - Invoice number, status, quantity and amounts. They are generated or
      numeric.
- **Text classes for C9: CLOSED, ENUMERATED.** Missing; empty; spaces
  only; one line; many lines; one word wider than the column; LF, CRLF, CR
  and blank lines; tabs; control characters and soft hyphens; characters
  outside Latin-1; 5,000 characters; taller than a page.
- **Things kept on one page:** a row that fits (P2) and the totals (P5).
  Not kept together, as today: the notes block, the status line, and the
  Bill To block.
- **Callers: CLOSED, ENUMERATED.** The five under "Must not change". None
  needs a change.

### Amendment 1

Added on 2026-12-27, after acceptance and before any code, from probes of
the PDF reader and of fpdf2 2.8.7. P1 to P4 are unchanged.
- **Normalized text** also removes characters with no glyph. The library
  drops a soft hyphen and treats a form feed as a line break, so I1 could
  not hold for them as first written.
- **I1** says how text is compared: ignoring whitespace.
- **P5** says the gap above the totals belongs to them. Without that, I4
  and P5 disagree when the lines fit and the gap does not.
- **C9** gains the class "control characters and soft hyphens".
- The reader is pypdf 7.4.2. It reports each printed string with its
  position, font and size, which settles the "if it cannot report
  positions" condition under Mechanism.

### Files touched

- `plans/PR-Invoice-PDF-Wrap-Contract.md`

## Mechanism

The implementation slice:
- writes C8 first, from main, and runs it on main;
- replaces the two character cuts with wrapped descriptions and rows of
  measured height (P1);
- adds one place that decides whether a row or the totals fit, and uses it
  for both (P2, P5), with the line-by-line path for an over-tall row (P3);
- wraps the six Bill To values (P4);
- adds C1 to C9 to `tests/test_invoice_pdf.py` and installs the test-only
  PDF reader where that file runs;
- attaches one rendered sample to the PR;
- requires a restart of the processes that render invoices. That is an
  operator step.

8d41c9809 is not the starting point. It stays unpushed until this contract
is accepted, then is replaced by the implementation.

## Intentional

- **The totals rule is in scope.** It is a defect on main today, and it has
  the same cause as the wrapping failure: page breaks decided between
  cells. One mechanism fixes both.
- **All six Bill To values, not only "For:".** They share one call shape
  and lose text the same way.
- **No length limit.** See the restriction review.
- **Stored PDFs are not re-rendered.** They are records of what was sent.
- **The table heading is not repeated on later pages, and the invoice
  number is not added to them.** Measured on main: page 2 has neither.
  Both are layout choices for the operator, not part of printing text in
  full.

## Deferred

- Repeating the table heading and showing the invoice number on later
  pages. Operator's layout decision.
- Wrapping or limiting the line-item date and the tax label (Closure
  declarations).
- A length limit where line items are written, if the operator wants one.
- The implementation, after acceptance.

Parked hardening: none.

## Verification

- Every measurement cited above came from a probe run on 2026-12-27 with
  made-up invoices: against main (e25e32c13) for problems 1 to 4, and
  against 8d41c9809 for problem 5.
- The library facts (the table builder raising on an over-tall row, how
  LF, CRLF, CR and tabs are laid out) came from a probe of fpdf2 2.8.7, the
  version pinned in `requirements.txt`.
- On main, `tests/test_invoice_pdf.py` ran 11 passed and the field-set test
  ran 1 passed.
- No live invoice was read. This file holds no customer names, invoice
  numbers or amounts.

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Invoice-PDF-Wrap-Contract.md` | 421 |
| **Total** | **421** |
