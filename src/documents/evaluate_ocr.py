"""Measure how scanned pages are read, against pages whose text is known.

`python -m src.documents.evaluate_ocr <folder> --threshold 95`

The folder holds pages (JPG, PNG, WebP or PDF) and, beside each, a `.txt` of the same name with
the text as it is printed on it. A page without its text, or a text without its page, stops the
run: a sample with holes measures something else.

Two figures, and the run passes when both reach `--threshold`:

- **characters**: how much of the printed text was read as it is, over the whole sample (one
  hundred less the character error rate). Case and accents count; line breaks and repeated
  spaces do not.
- **document numbers**: of the numbers on the pages that could be a patient's, how many were
  read exactly. A page can be 99% right and have the wrong patient's number, and that number is
  what a match is proposed from.

Numbers that were read and are on no page are listed too: they are what could propose a
stranger. Exit status 0 on a pass, 1 on a fail, 2 when the folder or the configuration is
unusable.

**The pages are records made for this test or cleaned of who they are about, never a patient's
own until the compliance gate is signed** (rule 7): they are sent to the configured provider.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from src.core.config import get_settings
from src.documents.ocr import OcrEngine, engine_from
from src.documents.service import candidate_document_numbers, sniff_type


class Unusable(Exception):
    """The folder cannot be measured; the message says why."""


@dataclass(frozen=True)
class Page:
    path: Path
    mime_type: str
    #: What is printed on it, tidied.
    text: str


@dataclass(frozen=True)
class Result:
    page: Page
    read: str

    @property
    def errors(self) -> int:
        """Characters to insert, delete or replace, and never more than the page has."""
        return min(Levenshtein.distance(self.page.text, self.read), len(self.page.text))

    @property
    def numbers(self) -> set[str]:
        return set(candidate_document_numbers(self.page.text))

    @property
    def numbers_read(self) -> set[str]:
        return set(candidate_document_numbers(self.read))


@dataclass(frozen=True)
class Score:
    characters: float
    numbers: float

    def passes(self, threshold: float) -> bool:
        return min(self.characters, self.numbers) >= threshold


def tidy(text: str) -> str:
    return " ".join(text.split())


def read_pages(folder: Path) -> list[Page]:
    if not folder.is_dir():
        raise Unusable(f"{folder} is not a folder")
    files = sorted(path for path in folder.iterdir() if path.is_file())
    texts = {path.stem: path for path in files if path.suffix.lower() == ".txt"}
    pages = []
    for path in files:
        if path.suffix.lower() == ".txt":
            continue
        mime_type = sniff_type(path.read_bytes())
        if mime_type is None:
            raise Unusable(f"{path.name} is not a JPG, PNG, WebP or PDF")
        written = texts.pop(path.stem, None)
        text = tidy(written.read_text(encoding="utf-8-sig")) if written else ""
        if not text:
            raise Unusable(f"{path.name} has no text to compare with: write {path.stem}.txt")
        pages.append(Page(path, mime_type, text))
    if texts:
        raise Unusable(f"no page for {', '.join(sorted(path.name for path in texts.values()))}")
    if not pages:
        raise Unusable(f"no pages in {folder}")
    return pages


def measure(pages: Iterable[Page], engine: OcrEngine, *, pause: float = 0) -> list[Result]:
    results: list[Result] = []
    for page in pages:
        if results:
            time.sleep(pause)
        try:
            read = engine.extract(page.path.read_bytes(), mime_type=page.mime_type)
        except Exception as error:
            # The type and the status only: a provider's own message can quote the key.
            status = getattr(error, "status_code", None)
            raise Unusable(
                f"the engine did not read {page.path.name}: {type(error).__name__}"
                + (f" ({status})" if status else "")
            ) from None
        results.append(Result(page, tidy(read)))
    return results


def score(results: list[Result]) -> Score:
    """Over the sample as a whole, so a page with three words weighs as three words."""
    characters = sum(len(r.page.text) for r in results)
    expected = sum(len(r.numbers) for r in results)
    exact = sum(len(r.numbers & r.numbers_read) for r in results)
    if not expected:
        raise Unusable("no page has a document number: the sample cannot show they are read")
    return Score(
        characters=100 * (1 - sum(r.errors for r in results) / characters),
        numbers=100 * exact / expected,
    )


def report(results: list[Result], threshold: float) -> str:
    lines = []
    for r in results:
        lines.append(
            f"{100 * (1 - r.errors / len(r.page.text)):5.1f}%  {r.page.path.name}: "
            f"{len(r.numbers & r.numbers_read)} of {len(r.numbers)} document number(s)"
        )
        if wrong := sorted(r.numbers_read - r.numbers):
            lines.append(f"        read and not on the page: {', '.join(wrong)}")
    total = score(results)
    lines.append("")
    lines.append(
        f"{len(results)} pages: characters {total.characters:.1f}%, "
        f"document numbers {total.numbers:.1f}%"
    )
    lines.append(f"{'PASS' if total.passes(threshold) else 'FAIL'}: needs {threshold:g}% in both")
    return "\n".join(lines)


def main(argv: list[str] | None = None, engine: OcrEngine | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="pages, each with its text beside it")
    parser.add_argument("--threshold", type=float, default=95.0, help="%% to pass, in both figures")
    parser.add_argument(
        "--pause", type=float, default=0.0, help="seconds between pages, for a rate-limited tier"
    )
    args = parser.parse_args(argv)
    reader = engine or engine_from(get_settings())
    if reader is None:
        print("no OCR engine configured: set DOCUMENT_OCR_API_KEY and _MODEL", file=sys.stderr)
        return 2
    try:
        results = measure(read_pages(args.folder), reader, pause=args.pause)
        print(f"Engine: {reader.model}\n{report(results, args.threshold)}")
        return 0 if score(results).passes(args.threshold) else 1
    except Unusable as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
