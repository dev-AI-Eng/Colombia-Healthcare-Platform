"""The OCR measurement (M8): what passes, what fails, and what is no sample at all."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.documents import evaluate_ocr as ev

PNG = b"\x89PNG "
PAGE = "Historia clínica\nPaciente: Ana Gómez  C.C. 1.020.304.050\nControl en ocho días."


class Reads:
    """Reads, for each page's bytes, the words it is given."""

    model = "fake-ocr"

    def __init__(self, words: dict[bytes, str]) -> None:
        self.words = words

    def extract(self, image: bytes, *, mime_type: str) -> str:
        assert mime_type == "image/png"
        return self.words[image]


def _sample(folder: Path, *read: str) -> Reads:
    """One page per reading, all printed with `PAGE`."""
    words = {}
    for number, text in enumerate(read):
        content = PNG + str(number).encode()
        (folder / f"{number}.png").write_bytes(content)
        (folder / f"{number}.txt").write_text(PAGE, encoding="utf-8")
        words[content] = text
    return Reads(words)


def test_a_page_read_as_printed_passes_whatever_its_line_breaks(tmp_path: Path) -> None:
    engine = _sample(tmp_path, PAGE.replace("\n", " \n\n "))
    assert ev.main([str(tmp_path), "--threshold", "100"], engine) == 0


def test_a_wrong_number_fails_a_page_that_is_otherwise_right(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One character in eighty: 98.7% right, and the patient is somebody else."""
    engine = _sample(tmp_path, PAGE.replace("304", "804"))
    assert ev.main([str(tmp_path), "--threshold", "95"], engine) == 1
    said = capsys.readouterr().out
    assert "read and not on the page: 1020804050" in said
    assert "FAIL" in said


def test_a_badly_read_text_fails_with_its_numbers_right(tmp_path: Path) -> None:
    engine = _sample(tmp_path, "C.C. 1.020.304.050")
    assert ev.main([str(tmp_path), "--threshold", "95"], engine) == 1


def test_the_score_is_of_the_sample_and_an_invented_page_costs_no_more_than_itself(
    tmp_path: Path,
) -> None:
    engine = _sample(tmp_path, PAGE, PAGE, PAGE, "inventado " * 200)
    total = ev.score(ev.measure(ev.read_pages(tmp_path), engine))
    assert total == ev.Score(characters=75.0, numbers=75.0)


def test_what_cannot_be_measured_is_said_and_not_scored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(because: str) -> None:
        assert ev.main([str(tmp_path)], engine) == 2
        assert because in capsys.readouterr().err

    engine = _sample(tmp_path)
    refused("no pages")
    engine = _sample(tmp_path, PAGE)
    (tmp_path / "0.txt").unlink()
    refused("0.png has no text")
    (tmp_path / "0.txt").write_text("Sin número", encoding="utf-8")
    refused("no page has a document number")
    (tmp_path / "otra.txt").write_text(PAGE, encoding="utf-8")
    refused("no page for otra.txt")
    (tmp_path / "otra.txt").unlink()
    (tmp_path / "nota.docx").write_bytes(b"PK")
    refused("nota.docx is not a JPG")


def test_a_provider_that_fails_is_not_a_score_and_its_message_is_not_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Down(Reads):
        def extract(self, image: bytes, *, mime_type: str) -> str:
            raise ConnectionError("bad key sk-abc")

    _sample(tmp_path, PAGE)
    assert ev.main([str(tmp_path)], Down({})) == 2
    said = capsys.readouterr().err
    assert "0.png: ConnectionError" in said and "sk-abc" not in said
