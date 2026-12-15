"""Measure how voice notes are understood, against recordings with known answers.

`python -m src.conversation.evaluate_voice <folder> --threshold 95`

The folder holds audio clips and a `labels.csv` (semicolon-separated, like every CSV this
project reads from Colombia) with two columns, `file;expected`. `expected` is what the
speaker said, in the pipeline's terms:

- `1` to `7`: a numbered option (a date, "other dates", "cancel the appointment");
- `confirm`, `cancel`, `reschedule`: said in words;
- `none`: a clip that must not be acted on (silence, noise, a cough), which passes only
  when the note is refused and the patient asked again.

Each clip goes through the same three steps as a voice note on the webhook: the configured
transcriber, `voice.interpret`, then the classifier that reads typed text. Every result is
one of three:

- **exact**: what the speaker said;
- **asked**: refused or not understood, so the patient is asked to write -- a miss, but a
  safe one;
- **wrong**: an action the speaker did not ask for. The one that matters.

The run passes when the exact rate reaches `--threshold` and nothing is wrong. Exit status
0 on a pass, 1 on a fail, 2 when the folder or the configuration is unusable.

**The clips are recordings made for this test by speakers who agreed to it, never a
patient's voice note** (rule 7): they are sent to the configured speech provider, which is
the provider under measurement.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from src.channels.speech import FORMATS, transcriber_from
from src.conversation.classify import chosen_slot, classify_intent
from src.conversation.state import Intent
from src.conversation.voice import Transcriber, interpret
from src.core.config import get_settings

#: The numbered options an offer can show: five dates, then "other dates" and "cancel".
OPTIONS: Final = 7
WORDS: Final = (Intent.CONFIRM.value, Intent.CANCEL.value, Intent.RESCHEDULE.value)
NONE: Final = "none"
EXPECTED: Final = frozenset({*(str(n) for n in range(1, OPTIONS + 1)), *WORDS, NONE})

#: The mime type to send for each extension, the first FORMATS lists for it.
MIME_FOR: Final[dict[str, str]] = {}
for _mime, _extension in FORMATS.items():
    MIME_FOR.setdefault(_extension, _mime)

Verdict = Literal["exact", "asked", "wrong"]


class Unusable(Exception):
    """The folder cannot be measured; the message says why."""


@dataclass(frozen=True)
class Clip:
    file: str
    expected: str


@dataclass(frozen=True)
class Result:
    clip: Clip
    #: The transcript, as the engine returned it.
    heard: str
    #: What the pipeline would do with it: a number, an intent, or "none".
    outcome: str

    @property
    def verdict(self) -> Verdict:
        if self.outcome == self.clip.expected:
            return "exact"
        return "asked" if self.outcome == NONE else "wrong"


def outcome_of(text: str | None) -> str:
    """What the pipeline would act on, from the text `voice.interpret` let through."""
    if text is None:
        return NONE
    number = chosen_slot(text, OPTIONS)
    if number is not None:
        return str(number)
    intent = classify_intent(text).value
    return intent if intent in WORDS else NONE


def read_labels(folder: Path) -> list[Clip]:
    labels = folder / "labels.csv"
    if not labels.is_file():
        raise Unusable(f"{labels} not found")
    with labels.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    if not rows or not {"file", "expected"} <= set(rows[0]):
        raise Unusable("labels.csv needs the columns file;expected")
    clips = [Clip(row["file"].strip(), row["expected"].strip().lower()) for row in rows]
    for clip in clips:
        if clip.expected not in EXPECTED:
            raise Unusable(
                f"{clip.file}: expected {clip.expected!r} is not one of {sorted(EXPECTED)}"
            )
        if not (folder / clip.file).is_file():
            raise Unusable(f"{clip.file} is listed but not in the folder")
        if Path(clip.file).suffix.lstrip(".").lower() not in MIME_FOR:
            raise Unusable(f"{clip.file}: not a format the transcriber reads")
    return clips


def measure(folder: Path, clips: Iterable[Clip], transcriber: Transcriber) -> list[Result]:
    results = []
    for clip in clips:
        mime = MIME_FOR[Path(clip.file).suffix.lstrip(".").lower()]
        transcript = transcriber.transcribe((folder / clip.file).read_bytes(), mime_type=mime)
        results.append(Result(clip, transcript.text, outcome_of(interpret(transcript).text)))
    return results


def passes(results: list[Result], threshold: float) -> bool:
    exact = sum(r.verdict == "exact" for r in results)
    return (
        bool(results)
        and 100 * exact / len(results) >= threshold
        and not any(r.verdict == "wrong" for r in results)
    )


def report(results: list[Result], threshold: float) -> str:
    lines = [
        f"{r.verdict:5}  {r.clip.file}: expected {r.clip.expected}, got {r.outcome}  ({r.heard!r})"
        for r in results
    ]
    total = len(results) or 1
    counts = {v: sum(r.verdict == v for r in results) for v in ("exact", "asked", "wrong")}
    lines.append("")
    lines.append(
        f"{len(results)} clips: exact {counts['exact']} ({100 * counts['exact'] / total:.1f}%), "
        f"asked again {counts['asked']}, wrong {counts['wrong']}"
    )
    lines.append(
        f"{'PASS' if passes(results, threshold) else 'FAIL'}: needs {threshold:g}% exact "
        "and no wrong action"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None, transcriber: Transcriber | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="clips plus labels.csv")
    parser.add_argument("--threshold", type=float, default=95.0, help="exact %% to pass")
    args = parser.parse_args(argv)
    engine = transcriber or transcriber_from(get_settings())
    if engine is None:
        print("no transcriber configured: set SPEECH_TO_TEXT_API_KEY and _MODEL", file=sys.stderr)
        return 2
    try:
        clips = read_labels(args.folder)
    except Unusable as error:
        print(error, file=sys.stderr)
        return 2
    results = measure(args.folder, clips, engine)
    print(report(results, args.threshold))
    return 0 if passes(results, args.threshold) else 1


if __name__ == "__main__":
    raise SystemExit(main())
