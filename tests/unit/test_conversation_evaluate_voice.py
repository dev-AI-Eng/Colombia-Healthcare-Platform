"""The voice measurement: a wrong action fails the run whatever the exact rate."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from src.conversation import evaluate_voice as ev
from src.conversation.voice import Transcript


@dataclass
class FakeTranscriber:
    """Hears, for each clip's bytes, the words it is given."""

    words: dict[bytes, Transcript]
    model: str = "fake-whisper"
    mimes: list[str] = field(default_factory=list)

    def transcribe(self, audio: bytes, *, mime_type: str) -> Transcript:
        self.mimes.append(mime_type)
        return self.words[audio]


def _said(text: str, seconds: float = 1.5) -> Transcript:
    return Transcript(text=text, duration_seconds=seconds, speech_detected=True, confidence=0.9)


SILENCE = Transcript(text="Gracias.", duration_seconds=2.0, speech_detected=False)


def _folder(
    tmp_path: Path, rows: list[tuple[str, str, Transcript]]
) -> tuple[Path, FakeTranscriber]:
    words = {}
    for name, _, heard in rows:
        audio = name.encode()
        (tmp_path / name).write_bytes(audio)
        words[audio] = heard
    labels = "file;expected\n" + "".join(f"{name};{expected}\n" for name, expected, _ in rows)
    (tmp_path / "labels.csv").write_text(labels, encoding="utf-8")
    return tmp_path, FakeTranscriber(words)


@pytest.mark.parametrize(
    ("text", "outcome"),
    [
        ("la dos", "2"),
        ("opción siete", "7"),
        ("sí, confirmo", "confirm"),
        ("quiero cancelar la cita", "cancel"),
        ("mejor otro día", "reschedule"),
        ("a las tres", "none"),
        ("me duele la cabeza", "none"),
        (None, "none"),
    ],
)
def test_the_outcome_is_what_the_pipeline_would_act_on(text: str | None, outcome: str) -> None:
    assert ev.outcome_of(text) == outcome


def test_every_clip_is_scored_and_a_refused_note_is_asked_again_not_wrong(tmp_path: Path) -> None:
    folder, transcriber = _folder(
        tmp_path,
        [
            ("a.ogg", "2", _said("la dos")),
            ("b.ogg", "confirm", _said("sí, confirmo")),
            ("c.ogg", "none", SILENCE),
            ("d.ogg", "3", SILENCE),
        ],
    )

    results = ev.measure(folder, ev.read_labels(folder), transcriber)

    assert [r.verdict for r in results] == ["exact", "exact", "exact", "asked"]
    assert transcriber.mimes == ["audio/ogg"] * 4
    assert ev.passes(results, 75) and not ev.passes(results, 76)


def test_one_wrong_action_fails_the_run_even_above_the_threshold(tmp_path: Path) -> None:
    rows = [(f"{n}.ogg", "1", _said("la uno")) for n in range(19)]
    folder, transcriber = _folder(tmp_path, [*rows, ("x.ogg", "2", _said("la tres"))])

    results = ev.measure(folder, ev.read_labels(folder), transcriber)

    assert results[-1].verdict == "wrong"
    assert not ev.passes(results, 95)
    assert ev.main([str(folder), "--threshold", "95"], transcriber=transcriber) == 1


def test_a_clean_run_exits_zero_and_prints_the_rates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder, transcriber = _folder(tmp_path, [("a.ogg", "cancel", _said("cancelar"))])

    assert ev.main([str(folder)], transcriber=transcriber) == 0
    assert "exact 1 (100.0%)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("labels", "files"),
    [
        ("file;expected\na.ogg;confirmo\n", ["a.ogg"]),
        ("file;expected\na.ogg;1\n", []),
        ("file;expected\na.aac;1\n", ["a.aac"]),
        ("archivo;esperado\na.ogg;1\n", ["a.ogg"]),
    ],
    ids=["unknown_label", "missing_clip", "unreadable_format", "wrong_columns"],
)
def test_an_unusable_folder_is_refused_before_any_audio_is_sent(
    tmp_path: Path, labels: str, files: list[str]
) -> None:
    for name in files:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "labels.csv").write_text(labels, encoding="utf-8")
    transcriber = FakeTranscriber({})

    assert ev.main([str(tmp_path)], transcriber=transcriber) == 2
    assert transcriber.mimes == []
