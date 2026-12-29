"""Turning down an offer is read as that, and nothing else is.

`declines_offer` is only consulted while an offer is open, and what it decides
is the difference between a second round of dates and a cancelled
appointment: a bare "no" to "which of these dates?" must never cancel.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.conversation.classify import (
    OfferOption,
    chosen_slot,
    classify_intent,
    declines_offer,
    offer_option,
)
from src.conversation.facts import spell_date
from src.conversation.state import Intent


@pytest.mark.parametrize(
    "reply",
    [
        "ninguna",
        "Ninguno de esos",
        "NINGUNA",
        "no",
        "No",
        "no me sirve ninguna",
        "otras fechas",
        # Found in review: punctuation, and the shortened "ningún" that comes
        # before a masculine noun, both read as nothing.
        "No.",
        "No!",
        "Ningún horario me sirve",
        "ningún día",
    ],
)
def test_these_replies_turn_every_date_down(reply: str) -> None:
    assert declines_offer(reply)


@pytest.mark.parametrize(
    "reply",
    ["2", "el 3", "Si, confirmo", "cancelar", "No puedo ir, cancelar", "no gracias", "gracias"],
)
def test_a_pick_a_confirmation_or_a_cancellation_is_not_a_refusal(reply: str) -> None:
    assert not declines_offer(reply)


@pytest.mark.parametrize(
    ("day", "spelled"),
    [
        (dt.date(2026, 11, 25), "miércoles 25 de noviembre"),
        (dt.date(2026, 11, 28), "sábado 28 de noviembre"),
    ],
)
def test_offered_dates_are_spelled_with_their_accents(day: dt.date, spelled: str) -> None:
    """Patient-facing Spanish (rule 10). Found in the live run of the offer
    rounds, which listed "miercoles"."""
    assert spell_date(day) == spelled


@pytest.mark.parametrize(
    ("reply", "index"),
    [
        ("2", 2),
        ("el 2", 2),
        ("La opción 3", 3),
        ("opcion 5", 5),
        ("2 gracias", 2),
        ("quiero el 4, por favor", 4),
        ("Si, el 1", 1),
        ("2.", 2),
        ("el 3!", 3),
    ],
)
def test_one_number_is_a_pick(reply: str, index: int) -> None:
    assert chosen_slot(reply, 5) == index


@pytest.mark.parametrize(
    "reply",
    [
        # Found in the delivery campaign: each of these read as a pick of the
        # first number in it, which books a date the patient refused.
        "el 2 no",
        "no el 2",
        "no puedo el 2",
        "ni el 2 ni el 3",
        "tampoco el 3",
        "el 4 no puedo, el 5 sí",
        "no, el 3",
        "-1",
        # two options named: which one is not known
        "2 y 3",
        "el 2 o el 3",
        # a number that is a quantity or a time, not an option
        "1 hora antes",
        "5 minutos",
        "a las 10",
        "el 2 de diciembre",
        "10:30",
        # out of range or absent
        "6",
        "0",
        "",
    ],
)
def test_a_reply_that_is_not_one_clear_choice_is_not_a_pick(reply: str) -> None:
    assert chosen_slot(reply, 5) is None


# ------------------------------------- the client's request of 29 November: words
# Patients write numbers as words and ordinals ("el primero", "la segunda",
# "opcion tres") as often as digits. The same rule holds as for digits: one clear
# choice or nothing, because a pick books an appointment.


@pytest.mark.parametrize(
    ("reply", "index"),
    [
        ("el primero", 1),
        ("la primera", 1),
        ("primero", 1),
        ("la segunda", 2),
        ("el segundo", 2),
        ("el tercero", 3),
        ("la tercera", 3),
        ("el cuarto", 4),
        ("la cuarta opción", 4),
        ("el quinto", 5),
        ("la quinta", 5),
        ("uno", 1),
        ("dos", 2),
        ("opción uno", 1),
        ("la opción tres", 3),
        ("número cinco", 5),
        ("opcion numero 4", 4),
        ("quiero la segunda", 2),
        ("me sirve el tercero", 3),
        ("la primera, gracias", 1),
        ("elijo la opción cuatro por favor", 4),
        ("Sí, la tercera", 3),
        ("el número 2", 2),
        ("numero 1", 1),
        ("la 4", 4),
        ("OPCIÓN 2", 2),
        ("la primera opcion por favor", 1),
    ],
)
def test_a_number_in_words_or_an_ordinal_is_a_pick(reply: str, index: int) -> None:
    assert chosen_slot(reply, 5) == index


@pytest.mark.parametrize(
    "reply",
    [
        # a negation anywhere: the patient may be refusing that very date
        "la segunda no",
        "no la segunda",
        "no quiero la opción uno",
        "ni la primera ni la tercera",
        "tampoco la cuarta",
        # two choices named, or words that are not a choice
        "la primera o la segunda",
        "el segundo y el tercero",
        "uno o dos",
        "una cita",
        # a time or a quantity, not an option
        "la una",
        "a la una",
        "a las tres",
        "a las 3",
        "a primera hora",
        "la primera hora",
        "el primer día",
        "mi primera vez",
        "dos horas antes",
        "tres días después",
        # outside what was offered
        "la sexta",
        "el séptimo",
        "cuarenta",
        "quiero algo más tarde",
    ],
)
def test_words_that_are_not_one_clear_choice_are_not_a_pick(reply: str) -> None:
    assert chosen_slot(reply, 5) is None


# --------------------------- the two numbered options after the dates (6 and 7)


@pytest.mark.parametrize(
    ("reply", "shown", "expected"),
    [
        ("6", 5, OfferOption.OTHER_DATES),
        ("opción 6", 5, OfferOption.OTHER_DATES),
        ("la opcion 6", 5, OfferOption.OTHER_DATES),
        ("seis", 5, OfferOption.OTHER_DATES),
        ("la sexta", 5, OfferOption.OTHER_DATES),
        ("el sexto", 5, OfferOption.OTHER_DATES),
        ("número seis", 5, OfferOption.OTHER_DATES),
        ("quiero la 6", 5, OfferOption.OTHER_DATES),
        ("7", 5, OfferOption.CANCEL),
        ("opción 7", 5, OfferOption.CANCEL),
        ("siete", 5, OfferOption.CANCEL),
        ("la séptima", 5, OfferOption.CANCEL),
        ("el septimo", 5, OfferOption.CANCEL),
        ("numero 7", 5, OfferOption.CANCEL),
        # fewer dates were offered, so the two options follow them
        ("4", 3, OfferOption.OTHER_DATES),
        ("5", 3, OfferOption.CANCEL),
        ("la cuarta", 3, OfferOption.OTHER_DATES),
        ("la quinta", 3, OfferOption.CANCEL),
    ],
)
def test_the_two_options_after_the_dates_are_read(
    reply: str, shown: int, expected: OfferOption
) -> None:
    assert offer_option(reply, shown) is expected


@pytest.mark.parametrize(
    ("reply", "shown", "expected"),
    [
        ("6", 5, OfferOption.CANCEL),
        ("7", 5, None),
        ("4", 3, OfferOption.CANCEL),
        ("5", 3, None),
        ("5", 5, None),
        ("8", 5, None),
    ],
)
def test_the_last_group_offers_only_cancel(
    reply: str, shown: int, expected: OfferOption | None
) -> None:
    assert offer_option(reply, shown, last=True) is expected


@pytest.mark.parametrize(
    ("reply", "shown"),
    [
        ("1", 5),  # a date, not an option
        ("5", 5),
        ("8", 5),  # past the last option
        ("6", 3),  # past the last option when three dates were offered
        ("no la 6", 5),
        ("6 no", 5),
        ("ni la 6 ni la 7", 5),
        ("6 y 7", 5),
        ("el 6 de diciembre", 5),
        ("a las 6", 5),
        ("", 5),
        ("la sexta", 0),  # nothing was offered
    ],
)
def test_a_reply_that_is_not_one_of_the_two_options_is_not_read_as_one(
    reply: str, shown: int
) -> None:
    assert offer_option(reply, shown) is None


# ------------------------------------------ natural wording for the other choices


@pytest.mark.parametrize(
    "reply",
    [
        "otras fechas",
        "quiero otras fechas",
        "otra fecha",
        "otras fechas por favor",
        "quiero ver otras fechas",
        "ninguna de estas fechas",
        "ninguna de esas",
        "otros horarios",
        "otras opciones",
        "quiero más fechas",
        "mas fechas por favor",
        "hay más opciones?",
    ],
)
def test_asking_for_other_dates_is_understood_in_natural_wording(reply: str) -> None:
    assert declines_offer(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "cancelar",
        "Cancelar",
        "cancelar la cita",
        "quiero cancelar mi cita",
        "cancela la cita",
        "cancelo la cita",
        "anula la cita",
        "ya no voy a ir a la cita",
    ],
)
def test_cancelling_is_understood_in_natural_wording(reply: str) -> None:
    assert classify_intent(reply) is Intent.CANCEL


@pytest.mark.parametrize(
    "reply",
    [
        "Si, confirmo",
        "sí, confirmo",
        "confirmo",
        "Confirmar",
        "si confirmo mi cita",
        "confirmada",
        "si",
        "si, ahí estaré",
        "claro que si",
    ],
)
def test_confirming_is_understood_in_natural_wording(reply: str) -> None:
    assert classify_intent(reply) is Intent.CONFIRM
