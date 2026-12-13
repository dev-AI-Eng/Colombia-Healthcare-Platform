"""A transcript is acted on only when every check passes; otherwise the agent asks."""

from __future__ import annotations

import pytest

from src.conversation.voice import (
    MAX_SECONDS,
    MIN_SECONDS,
    Interpretation,
    Refusal,
    Transcript,
    interpret,
)


def _t(
    text: str = "opción dos", seconds: float = 2.0, speech: bool = True, conf: float | None = None
):
    return Transcript(text=text, duration_seconds=seconds, speech_detected=speech, confidence=conf)


def test_a_clear_short_choice_is_passed_on_normalised() -> None:
    assert interpret(_t("  Opción   dos ")) == Interpretation("Opción dos")


def test_a_clip_with_no_speech_is_refused_even_if_the_model_wrote_something() -> None:
    assert interpret(_t("Gracias por ver el video", speech=False)).refusal is Refusal.NO_SPEECH


def test_a_clip_shorter_than_the_threshold_is_refused() -> None:
    assert interpret(_t("uno", seconds=MIN_SECONDS - 0.01)).refusal is Refusal.TOO_SHORT
    assert interpret(_t("uno", seconds=MIN_SECONDS)).text == "uno"


def test_a_long_note_is_not_a_choice() -> None:
    assert interpret(_t("uno", seconds=MAX_SECONDS + 1)).refusal is Refusal.TOO_LONG


def test_an_empty_transcript_is_refused() -> None:
    assert interpret(_t("   ")).refusal is Refusal.EMPTY


def test_far_more_text_than_could_have_been_said_is_a_hallucination() -> None:
    invented = "suscríbete al canal y activa la campanita " * 5
    assert interpret(_t(invented, seconds=2.0)).refusal is Refusal.TOO_MANY_CHARACTERS


@pytest.mark.parametrize(("conf", "ok"), [(0.59, False), (0.6, True), (0.95, True), (None, True)])
def test_a_low_engine_confidence_is_refused_when_one_is_reported(
    conf: float | None, ok: bool
) -> None:
    assert (interpret(_t(conf=conf)).text is not None) is ok


def test_a_refusal_never_carries_text() -> None:
    assert interpret(_t(speech=False)).text is None
