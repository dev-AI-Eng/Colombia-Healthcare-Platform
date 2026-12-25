"""The list of dates a patient reads: dates with their time and doctor, then the options.

The client's text of December 2026. It is what the classifier reads the reply against, so these
tests and `test_conversation_classify.py` describe one contract from its two ends.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.conversation import templates as T
from src.conversation.facts import SlotFact, VerifiedFacts
from src.conversation.validator import MessageKind, validate
from src.core.timezones import BOGOTA

DOCTORS = ("Sandra Olaya Gómez", "Luis Rojas Paz")


def _offer(dates: int, *, last: bool = False, repeated: bool = False) -> VerifiedFacts:
    slots = tuple(
        SlotFact(
            starts_at=dt.datetime(2026, 12, 1 + day, 8 + day, 0, tzinfo=BOGOTA),
            duration_minutes=20,
            doctor_name=DOCTORS[day % 2],
        )
        for day in range(dates)
    )
    return VerifiedFacts(
        patient_given_name="Ana",
        specialty="Cardiología",
        doctor_name="Pedro Lara",
        offered_slots=slots,
        last_offer=last,
        offer_repeated=repeated,
    )


def test_the_first_group_is_the_clients_text() -> None:
    assert T.render_offer(_offer(5)) == (
        "Señor(a) Ana, a continuación se presentan las opciones disponibles para su cita de "
        "Cardiología, a partir del martes 1 de diciembre:\n\n"
        "1. martes 1 de diciembre, 8:00 a.m., Sandra Olaya Gómez\n"
        "2. miércoles 2 de diciembre, 9:00 a.m., Luis Rojas Paz\n"
        "3. jueves 3 de diciembre, 10:00 a.m., Sandra Olaya Gómez\n"
        "4. viernes 4 de diciembre, 11:00 a.m., Luis Rojas Paz\n"
        "5. sábado 5 de diciembre, 12:00 p.m., Sandra Olaya Gómez\n\n"
        "6. Otras fechas disponibles\n"
        "7. Cancelar la cita"
    )


def test_the_second_group_keeps_cancel_on_the_clients_number() -> None:
    text = T.render_offer(_offer(5, last=True))

    assert text.startswith(
        "Señor(a) Ana, a continuación otras fechas disponibles para Cardiología:\n\n1. "
    )
    assert text.endswith("\n\n6. Cancelar la cita\n7. Otras fechas disponibles")


def test_a_list_sent_again_opens_with_the_warning() -> None:
    assert T.render_offer(_offer(5, repeated=True)) == (
        "Señor(a) Ana, debe escoger solo una de las opciones de la lista.\n\n"
        + T.render_offer(_offer(5))
    )


@pytest.mark.parametrize("dates", [1, 2, 3, 4])
def test_the_options_follow_however_many_dates_there_are(dates: int) -> None:
    """Fewer than five dates happens at the end of the doctors' calendars. The options are
    numbered after the last date, which is where `classify.offer_option` looks for them."""
    first = T.render_offer(_offer(dates)).splitlines()
    assert first[-2:] == [
        f"{dates + 1}. Otras fechas disponibles",
        f"{dates + 2}. Cancelar la cita",
    ]
    assert T.render_offer(_offer(dates, last=True)).splitlines()[-2:] == [
        f"{dates + 1}. Cancelar la cita",
        f"{dates + 2}. Otras fechas disponibles",
    ]


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("repeated", [False, True])
def test_the_whole_offer_passes_the_gate(last: bool, repeated: bool) -> None:
    facts = _offer(5, last=last, repeated=repeated)

    verdict = validate(T.render_offer(facts), facts, MessageKind.SLOT_OFFER)

    assert verdict.approved, verdict.findings


def test_a_doctor_who_is_not_in_the_offer_is_refused() -> None:
    facts = _offer(5)
    text = T.render_offer(facts).replace("Luis Rojas Paz", "Marta Ruiz Peña")

    assert not validate(text, facts, MessageKind.SLOT_OFFER).approved
