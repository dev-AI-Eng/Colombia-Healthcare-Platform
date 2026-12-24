"""Files people download: CSV, Excel and PDF.

Three writers and one rule. The rule is formula injection: a spreadsheet treats a
cell that starts with `=`, `+`, `-` or `@` as a formula, and a patient name or a
clinic's reason text is data somebody else typed. Every text cell is neutralised
before it is written (OWASP's "CSV injection" guidance):

- **CSV** gets a leading apostrophe, which spreadsheet programs read as "this is
  text". The value stays readable; it starts with `'`. A `+` and nothing but digits is
  left as it is: it is a phone, it can only ever be a number, and an apostrophe would
  break it for whatever system reads the file next.
- **Excel** stores the cell as a string with Excel's own quote-prefix flag, so it
  shows exactly as typed, is never evaluated, and stays text if someone edits it.

Numbers are written as numbers and are never neutralised: a negative delay is a
number, not a formula.

The PDF is written by hand, not by a library: a report here is lines of text in a
standard font, which PDF has supported natively since 1.0, and the dependency a PDF
library brings (an imaging stack) would be larger than this writer. Text is encoded
in WinAnsi, which covers Spanish (á, ñ, ¿) and the division and times signs; anything outside it prints as `?`.
"""

from __future__ import annotations

import csv
import io
import re
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import islice, zip_longest
from typing import Final

#: The characters that start a formula, by OWASP's list.
FORMULA_STARTS: Final = ("=", "+", "-", "@", "\t", "\r", "\n")

_PHONE: Final = re.compile(r"\+\d+")

Cell = str | int | float | None


def is_formula_like(value: str) -> bool:
    return value.startswith(FORMULA_STARTS)


def neutralise(value: Cell) -> Cell:
    """A text value safe to put in a CSV cell; numbers and blanks as they are."""
    if isinstance(value, str) and is_formula_like(value) and not _PHONE.fullmatch(value):
        return "'" + value
    return value


def to_csv(rows: Iterable[Sequence[Cell]]) -> bytes:
    """Semicolon-separated UTF-8 with a byte-order mark.

    The separator and the BOM are what Excel set to Spanish (Colombia) expects: it
    splits on `;`, because `,` is its decimal separator, and without the BOM it reads
    the file as ANSI and every accent comes out wrong.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";", lineterminator="\r\n")
    for row in rows:
        writer.writerow(["" if value is None else neutralise(value) for value in row])
    return ("﻿" + buffer.getvalue()).encode("utf-8")


def to_xlsx(
    sheets: Mapping[str, Sequence[Sequence[Cell]]],
    *,
    marked: Callable[[Sequence[Cell]], bool] = lambda row: False,
) -> bytes:
    """An .xlsx workbook, one sheet per entry.

    The first row of each is in bold and stays in view, the columns are as wide as what they
    hold, and the rows `marked` picks have a colour behind them.
    """
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    # Written row by row: fifty thousand rows kept as cell objects are half a gigabyte.
    workbook = Workbook(write_only=True)
    bold, colour = Font(bold=True), PatternFill("solid", start_color="FFF2CC")
    for title, rows in sheets.items():
        sheet = workbook.create_sheet(title=title[:31])
        sheet.freeze_panes = "A2"
        for column, width in enumerate(_widths(rows), start=1):
            sheet.column_dimensions[get_column_letter(column)].width = width
        for number, row in enumerate(rows):
            stands_out = marked(row)
            cells: list[object] = []
            for value in row:
                formula_like = False
                if isinstance(value, str):
                    # Excel has no way to write these, and refuses the whole file for one.
                    value = ILLEGAL_CHARACTERS_RE.sub("", value)
                    formula_like = is_formula_like(value)
                if not (formula_like or stands_out or number == 0):
                    # As it is: a cell object for each would take most of the time.
                    cells.append(value)
                    continue
                cell = WriteOnlyCell(sheet, value=value)
                if formula_like:
                    # Assigning "=..." makes openpyxl store a formula. Forcing the type
                    # back to string, with Excel's quote prefix, keeps it text.
                    cell.data_type = "s"
                    cell.quotePrefix = True
                if number == 0:
                    cell.font = bold
                if stands_out:
                    cell.fill = colour
                cells.append(cell)
            sheet.append(cells)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _widths(rows: Sequence[Sequence[Cell]]) -> list[int]:
    """In characters: enough for the first rows, within reason."""
    return [
        min(max(max(len(str(value)) for value in column) + 2, 10), 60)
        for column in zip_longest(*islice(rows, 200), fillvalue="")
    ]


#: A4 in points, and the layout of one page of text.
_PAGE_WIDTH, _PAGE_HEIGHT = 595, 842
_MARGIN = 50
_LEADING = 14
_SIZE = 10
_LINES_PER_PAGE = (_PAGE_HEIGHT - 2 * _MARGIN) // _LEADING
#: Helvetica at 10 points averages about 5 points a character; this keeps a line
#: inside the margins.
_CHARS_PER_LINE = 95


def _pdf_text(value: str) -> bytes:
    """A PDF string literal: WinAnsi bytes with the three special characters escaped."""
    raw = value.encode("cp1252", errors="replace")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def to_pdf(lines: Iterable[tuple[str, bool]]) -> bytes:
    """A4 pages of text. Each line is (text, bold); long lines wrap.

    Written as an uncompressed PDF 1.4 with the standard Helvetica fonts, so every
    reader has them and nothing is embedded.
    """
    wrapped: list[tuple[str, bool]] = []
    for text, bold in lines:
        parts = textwrap.wrap(text, _CHARS_PER_LINE) or [""]
        wrapped.extend((part, bold) for part in parts)
    pages = [
        wrapped[start : start + _LINES_PER_PAGE]
        for start in range(0, max(len(wrapped), 1), _LINES_PER_PAGE)
    ]

    # Objects 1-4 are fixed; each page then takes two: the page and its content.
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # the page tree, written once the page ids are known
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    ]
    page_ids: list[int] = []
    for page in pages:
        body = [
            b"BT",
            f"{_LEADING} TL {_MARGIN} {_PAGE_HEIGHT - _MARGIN} Td".encode(),
        ]
        for text, bold in page:
            font = b"/F2" if bold else b"/F1"
            body.append(font + b" %d Tf " % _SIZE + _pdf_text(text) + b" Tj T*")
        body.append(b"ET")
        stream = b"\n".join(body)
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content_id = len(objects)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] "
            b"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents %d 0 R >>"
            % (_PAGE_WIDTH, _PAGE_HEIGHT, content_id)
        )
        page_ids.append(len(objects))
    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for number, body_bytes in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body_bytes + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)
