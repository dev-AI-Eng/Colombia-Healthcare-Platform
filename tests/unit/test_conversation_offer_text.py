"""The offer a patient reads: dates, then the two choices that are not dates.

The client's request of 29 November: "I want other dates" and "Cancel
appointment" are numbered options inside the list, after the dates, not only
words in the last sentence, so a patient who does not want to type words can
answer with one number. The text is what the classifier reads the reply
against, so these tests and `test_conversation_classify.py` describe one
contract from its two ends.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.conversation import templates as T
from src.conversation.facts import SlotFact, VerifiedFacts
from src.conversation.validator import MessageKind, validate
from src.core.timezones import BOGOTA

DOCTOR = "Sandra Olaya Gómez"


def _offer(dates: int, *, last: bool = False) -> VerifiedFacts:
    slots = tuple(
        SlotFact(
            starts_at=dt.datetime(2026, 12, 1 + day, 8 + day, 0, tzinfo=BOGOTA),
            duration_minutes=20,
        )
        for day in range(dates)
    )
    return VerifiedFacts(doctor_name=DOCTOR, offered_slots=slots, last_offer=last)


def test_the_first_group_lists_the_dates_then_other_dates_then_cancel() -> None:
    lines = T.render_offer(_offer(5)).splitlines()

    assert lines[0] == f"Estos son los horarios disponibles con {DOCTOR}:"
    assert [line[:2] for line in lines[1:8]] == ["1.", "2.", "3.", "4.", "5.", "6.", "7."]
    assert lines[6] == "6. Quiero otras fechas"
    assert lines[7] == "7. Cancelar la cita"
    assert lines[8] == "Responda con el número de la opción que prefiera."
    assert len(lines) == 9


def test_the_last_group_does_not_promise_dates_that_are_not_there() -> None:
    """After the second group there is no third: "other dates" would lead to the
    closing message, so the option says what it is. The numbers stay put, so a
    patient who learned "7 cancels" from the first list is still right."""
    lines = T.render_offer(_offer(5, last=True)).splitlines()

    assert lines[6] == "6. Ninguna de estas fechas"
    assert lines[7] == "7. Cancelar la cita"
    assert "otras fechas" not in T.render_offer(_offer(5, last=True))


@pytest.mark.parametrize("dates", [1, 2, 3, 4])
def test_the_two_options_follow_however_many_dates_there_are(dates: int) -> None:
    """Fewer than five dates happens at the end of a doctor's calendar. The
    options are numbered after the last date, which is where
    `classify.offer_option` looks for them."""
    lines = T.render_offer(_offer(dates)).splitlines()

    assert lines[dates + 1] == f"{dates + 1}. Quiero otras fechas"
    assert lines[dates + 2] == f"{dates + 2}. Cancelar la cita"


def test_the_old_footer_wording_is_gone() -> None:
    text = T.render_offer(_offer(5))

    assert "NINGUNA" not in text and "CANCELAR si desea" not in text


@pytest.mark.parametrize("last", [False, True])
def test_the_whole_offer_passes_the_gate(last: bool) -> None:
    """The option lines carry no fact: no date, time, number of two digits or
    name, so the provenance stage has nothing new to resolve."""
    facts = _offer(5, last=last)
    text = T.render_offer(facts)

    verdict = validate(text, facts, MessageKind.SLOT_OFFER)

    assert verdict.approved, verdict.findings
