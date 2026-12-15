"""Voice notes in: when is a transcript safe to treat as the patient's message?

Speech-to-text is a guess, and Whisper-family models are known to invent text on
silence and on very short clips. So a transcript is never acted on by default.
`interpret` returns the text to hand to the same classifier as typed text only
when every check passes, and otherwise says why not; the graph then answers with
the "not understood" reply and asks again, which is the safe direction (the
client's rule: if unsure, ask, never act).

A transcript is patient text, so it is untrusted data like any other message
(rule 3): this module decides whether to pass it on, never what it means.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol

#: Below this a clip is a click or a breath, and the model fills it with words.
MIN_SECONDS: Final = 0.7
#: A voice note answering a numbered list is a few words. Longer is not a choice.
MAX_SECONDS: Final = 60.0
#: Spoken Spanish runs well under this; faster means the model wrote more than was said.
MAX_CHARS_PER_SECOND: Final = 25.0
#: Below this the engine itself was not sure. Applies only when the engine reports one.
MIN_CONFIDENCE: Final = 0.6


@dataclass(frozen=True)
class Transcript:
    text: str
    duration_seconds: float
    #: Whether a voice-activity check heard speech at all.
    speech_detected: bool
    confidence: float | None = None


class Transcriber(Protocol):
    """A speech-to-text engine. Implementations live outside this module so the
    provider can be swapped after the measurement (ADR-07)."""

    #: The model the audio goes to, for the audit entry that records the disclosure.
    model: str

    def transcribe(self, audio: bytes, *, mime_type: str) -> Transcript: ...


class Refusal(StrEnum):
    NO_SPEECH = "no_speech"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    EMPTY = "empty"
    TOO_MANY_CHARACTERS = "too_many_characters"
    LOW_CONFIDENCE = "low_confidence"


@dataclass(frozen=True)
class Interpretation:
    #: The text to classify, or None when the audio must not be acted on.
    text: str | None
    refusal: Refusal | None = None


def interpret(transcript: Transcript) -> Interpretation:
    text = " ".join(transcript.text.split())
    if not transcript.speech_detected:
        return Interpretation(None, Refusal.NO_SPEECH)
    if transcript.duration_seconds < MIN_SECONDS:
        return Interpretation(None, Refusal.TOO_SHORT)
    if transcript.duration_seconds > MAX_SECONDS:
        return Interpretation(None, Refusal.TOO_LONG)
    if not text:
        return Interpretation(None, Refusal.EMPTY)
    if len(text) / transcript.duration_seconds > MAX_CHARS_PER_SECOND:
        return Interpretation(None, Refusal.TOO_MANY_CHARACTERS)
    if transcript.confidence is not None and transcript.confidence < MIN_CONFIDENCE:
        return Interpretation(None, Refusal.LOW_CONFIDENCE)
    return Interpretation(text)
