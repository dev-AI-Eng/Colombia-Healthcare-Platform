"""The spoken form changes digits to words and adds nothing else (rule 4)."""

from __future__ import annotations

import re

import pytest

from src.conversation.spoken import number_words, to_spoken


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "cero"),
        (1, "uno"),
        (16, "dieciséis"),
        (21, "veintiuno"),
        (30, "treinta"),
        (45, "cuarenta y cinco"),
        (100, "cien"),
        (101, "ciento uno"),
        (215, "doscientos quince"),
        (500, "quinientos"),
        (999, "novecientos noventa y nueve"),
    ],
)
def test_cardinals(n: int, words: str) -> None:
    assert number_words(n) == words


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "martes 15 de diciembre a las 8:00 a.m.",
            "martes quince de diciembre a las ocho de la mañana",
        ),
        (
            "lunes 30 de noviembre a las 2:40 p.m.",
            "lunes treinta de noviembre a las dos y cuarenta de la tarde",
        ),
        (
            "el 1 de diciembre a las 1:20 p.m.",
            "el primero de diciembre a la una y veinte de la tarde",
        ),
        ("a las 12:00 p.m.", "a las doce del mediodía"),
        ("a las 7:30 p.m.", "a las siete y treinta de la noche"),
        ("a las 12:30 a.m.", "a las doce y treinta de la madrugada"),
        ("a las 11:20 a.m.", "a las once y veinte de la mañana"),
    ],
)
def test_dates_and_times_are_read_as_a_person_would(written: str, spoken: str) -> None:
    assert to_spoken(written) == spoken


def test_a_numbered_offer_is_read_with_its_option_numbers() -> None:
    text = (
        "Estos son los horarios disponibles con Dr(a). Yesid Bravo:\n"
        "1. martes 1 de diciembre a las 8:00 a.m.\n"
        "6. Quiero otras fechas\n"
        "7. Cancelar la cita\n"
        "Responda con el número de la opción que prefiera."
    )
    spoken = to_spoken(text)
    assert "Dr(a)" not in spoken and "Yesid Bravo" in spoken
    assert "Opción uno: martes primero de diciembre a las ocho de la mañana" in spoken
    assert "Opción seis: Quiero otras fechas" in spoken
    assert "Opción siete: Cancelar la cita" in spoken
    assert not re.search(r"\d", spoken)


def test_a_phone_number_is_read_digit_by_digit_after_its_country_code() -> None:
    assert to_spoken("por favor llame a la clínica al +57 601 555 0101.") == (
        "por favor llame a la clínica al más cincuenta y siete, seis cero uno, "
        "cinco cinco cinco, cero uno cero uno."
    )


def test_an_unformatted_phone_number_is_read_digit_by_digit() -> None:
    assert (
        to_spoken("llame al 6015550101")
        == "llame al seis cero uno cinco cinco cinco cero uno cero uno"
    )


def test_an_address_and_minutes_lose_their_symbols_and_digits() -> None:
    spoken = to_spoken("Por favor llegue 30 minutos antes. Dirección: Calle 100 # 15-20, Bogotá.")
    assert "treinta minutos" in spoken
    assert "Dirección: Calle cien número quince veinte, Bogotá." in spoken
    assert not re.search(r"\d", spoken)


def test_nothing_is_added_beyond_the_words_of_the_text_and_numbers_written_out() -> None:
    """Every word of the output is a word of the input, or a number/period word."""
    allowed = set(
        [
            "cero",
            "uno",
            "dos",
            "tres",
            "cuatro",
            "cinco",
            "seis",
            "siete",
            "ocho",
            "nueve",
            "diez",
            "once",
            "doce",
            "trece",
            "catorce",
            "quince",
            "dieciséis",
            "diecisiete",
            "dieciocho",
            "diecinueve",
            "veinte",
            "veintiuno",
            "veintidós",
            "veintitrés",
            "veinticuatro",
            "veinticinco",
            "veintiséis",
            "veintisiete",
            "veintiocho",
            "veintinueve",
            "treinta",
            "cuarenta",
            "cincuenta",
            "sesenta",
            "setenta",
            "ochenta",
            "noventa",
            "cien",
            "ciento",
            "primero",
            "y",
            "a",
            "la",
            "las",
            "de",
            "del",
            "mañana",
            "tarde",
            "noche",
            "mediodía",
            "madrugada",
            "opción",
            "número",
            "más",
        ]
    )
    text = (
        "Su cita quedó confirmada para el lunes 30 de noviembre a las 2:40 p.m. con Dr(a). Sandra "
        "Olaya Gómez. Por favor llegue 30 minutos antes. Dirección: Calle 100 # 15-20, Bogotá."
    )
    words = set(re.findall(r"[a-záéíóúñ]+", to_spoken(text).lower()))
    original = set(re.findall(r"[a-záéíóúñ]+", text.lower()))
    assert words - original <= allowed, words - original - allowed
